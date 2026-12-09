"""
ui.py — the entire interface (HTML + CSS + JS) as one string.

Pure markup: no model, and the only Python is the piece-set injection at the
bottom (`PIECE_URI`: python-chess's cburnett SVGs as data URIs). The page talks to `LensApi` (bridge.py)
over `window.pywebview.api`. Edit the app's look and front-end behavior here.
"""

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChessformerLens</title>
<style>
  /* Pitch-black neutrals — the app's original scheme, restored 2026-08 after a
     brief lighter run (see interp_plot.py, which still carries the lifted set
     for the paper figures). Mirrored in app.py's window background_color; the
     notebook widgets (interp_widget.py) intentionally stay lighter.
     The lifted set was:
       --bg:#181c24; --panel:#20252f; --panel2:#262c38; --line:#333b4a;
       --chart-bg:#1a1f29; */
  :root{
    --bg:#0e1014; --panel:#161a21; --panel2:#1b2029; --line:#262c37;
    --chart-bg:#0f131a;   /* insets: policy bars, fen box, gab readout, mlsvg */
    --text:#e7eaf0; --muted:#8b93a3; --accent:#6ea8fe; --accent2:#7bd88f;
    --sq-light:#c9d1dc; --sq-dark:#6b7686;
    --hl:rgba(245,213,107,.28); --sel:#7bd88f; --win:#5fb878; --draw:#6b7480; --loss:#d9606a;
    --abl:#ff5d6c;   /* single-head ablation — its overlay on the policy chart */
    --ring-out:#ffffff; --ring-in:#18181b;   /* the query lens, as interp_plot draws it: white halo, dark ring */
    --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    --dock:128px;   /* height of the always-visible peek of the bottom drawer */
    --head:44px;    /* height of the header bar */
    --side:940px;   /* width the three columns beside the board need */
  }
  /* the light theme (the header's Light / Dark button, setLight) */
  html.light{--bg:#f3f4f6; --panel:#ffffff; --panel2:#f1f3f6; --line:#d5dae2; --chart-bg:#f8f9fb;
    --text:#1b2130; --muted:#5f6b7c; --accent:#2f6fde; --accent2:#1f9d55;
    --sq-light:#eceff4; --sq-dark:#9aa7b8; --win:#3fae68; --loss:#d9535f}
  html.light button.primary, html.light .chip.active{color:#fff}
  html.light .drawer{box-shadow:0 -8px 30px rgba(20,30,50,.12)}
  html.light #board, html.light #tip{box-shadow:0 6px 24px rgba(20,30,50,.18)}
  html.light .attboard, html.light .nrow canvas{background:#fff}
  html.light .wdl .d{background:#b9c0cb;color:#1b2130}
  html.light .legbar.div{background:linear-gradient(90deg, rgb(64,132,234), #fff, rgb(244,134,58))}
  html.light svg [stroke="#262c37"], html.light svg [stroke="#3a4252"]{stroke:#d5dae2}
  html.light svg [fill="#262c37"]{fill:#e3e7ee}
  html.light svg [fill="#3a4252"]{fill:#b9c0cb}
  html.light #ablgrid .agc.cell.excl{background:repeating-linear-gradient(45deg,#eef0f4,#eef0f4 3px,#e0e4ea 3px,#e0e4ea 6px)}
  html.light #promo, html.light #loading, html.light #picker, html.light #guide{background:rgba(240,242,246,.85)}
  html.light #gameover{background:rgba(255,255,255,.92)}
  html.light .attcoord{color:rgba(20,24,30,.75);text-shadow:0 0 2px rgba(255,255,255,.9)}
  *{box-sizing:border-box}
  html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;}
  .wrap{display:flex;gap:18px;padding:12px 20px calc(var(--dock) + 8px);height:calc(100% - var(--head));
    align-items:flex-start;justify-content:center;overflow:hidden;
    transform-origin:top center;transition:transform .24s ease}
  /* while the microscope is up, the whole top layout shrinks toward the top so the
     drawer can rise 1.5in above the columns' bottom edge without covering anything */
  body.microscope .wrap{transform:scale(var(--shrink,1))}
  /* simple play: just the game. The two interp columns, the microscope drawer,
     the steer bar and the scanned-positions strip go, and the dock space with them */
  body.simple .arch, body.simple .neur, body.simple #mlens, body.simple #steerbar,
  body.simple #mpstrip, body.simple .right>.card{display:none !important}
  /* the moves card takes the right column: as wide as the board leaves, as tall
     as the board, the move list filling it in a readable size */
  body.simple .right{max-width:none}
  body.simple #movescard{display:flex !important;flex-direction:column;flex:1;min-height:0;width:auto}
  body.simple .moves{flex:1;max-height:none;font-size:16px;line-height:1.8;color:var(--text)}
  body.simple .status{font-size:13px}
  body.simple .wrap{padding-bottom:16px}
  /* and the board takes the room: the window's height under the header, or its
     width less the moves card */
  body.simple #boardwrap{width:min(calc(100vh - 100px), calc(100vw - 420px));
    height:min(calc(100vh - 100px), calc(100vw - 420px))}
  .left{display:flex;flex-direction:column;gap:10px}
  .right{flex:1 1 280px;display:flex;flex-direction:column;gap:12px;min-width:250px;max-width:400px;height:100%}
  .arch{flex:1 1 350px;min-width:350px;max-width:440px;display:flex;flex-direction:column;height:100%}
  .neur{flex:0 0 232px;display:flex;flex-direction:column;height:100%}

  /* the header bar: the name, the loaded model as a badge, links */
  .topbar{display:flex;align-items:center;gap:14px;height:var(--head);padding:0 20px;
    border-bottom:1px solid var(--line);white-space:nowrap}
  h1{font-size:16px;font-weight:600;margin:0}
  .sub{font-size:11px;color:var(--muted)}
  /* the badge gives way with an ellipsis in a narrow window (its full text is the tooltip) */
  #modelinfo{flex:0 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;font-size:12px;color:var(--muted);
    border:1px solid var(--line);border-radius:6px;padding:3px 9px;background:var(--panel)}
  #modelinfo b{color:var(--text);font-weight:600;margin-right:8px}
  .hbtns{display:flex;align-items:center;gap:6px;margin-left:auto;flex-shrink:0}
  .hbtns a{color:var(--muted);font-size:12px;text-decoration:none;padding:5px 8px}
  .hbtns a:hover{color:var(--text)}
  /* the steer set: the heads and neurons picked for steering, above the board */
  #steerbar{display:none;align-items:center;gap:6px;flex:0 1 auto;min-width:0;overflow:hidden;padding:3px 4px 3px 10px;
    border:1px solid rgba(255,93,108,.45);border-radius:8px;background:rgba(255,93,108,.06);font-size:11px}
  #steerbar.on{display:flex}
  #steerbar .lbl{font-family:var(--mono);color:#ff5d6c;font-weight:700}
  #steerbar .chip{font-family:var(--mono);padding:2px 7px}
  #steerbar .chip b{margin-left:5px;color:var(--muted);font-weight:400}
  #steerbar .chip:hover b{color:#ff5d6c}
  #steerbar input[type=range]{width:90px}
  #steerbar button{padding:3px 9px}
  #steerbar .note{font-family:var(--mono);color:var(--muted)}
  @media (max-width:1400px){ #steerbar .note{display:none} }      /* the policy chart shows the top move too */
  .agc.cell.picked{outline:2px solid #ff5d6c;outline-offset:-2px}
  .nrow.picked{background:rgba(255,93,108,.12)}
  #steerpick.on{background:#ff5d6c;color:#0a1220;border-color:#ff5d6c;font-weight:700}

  /* board: capped at 820px, otherwise what the window's height leaves after the
     header, the moves card under the board and the drawer's peek (the page never
     scrolls), or what its width leaves beside the columns */
  #boardwrap{--board:min(820px, calc(100vh - 336px), calc(100vw - var(--side)));
    position:relative;width:var(--board);height:var(--board)}
  #board{width:100%;height:100%;display:grid;grid-template-columns:repeat(8,1fr);
    grid-template-rows:repeat(8,1fr);border-radius:8px;overflow:hidden;
    box-shadow:0 10px 40px rgba(0,0,0,.45);user-select:none}
  #arrowsvg{position:absolute;inset:0;width:100%;height:100%;z-index:6;pointer-events:none}
  .sq{position:relative;display:flex;align-items:center;justify-content:center;cursor:default}
  .sq.light{background:var(--sq-light)} .sq.dark{background:var(--sq-dark)}
  .sq.lastmove::after{content:"";position:absolute;inset:0;background:var(--hl)}
  .sq.sel{box-shadow:inset 0 0 0 4px var(--sel)}
  /* game over: the mated king's square in red, and a banner across the board */
  .sq.mated{background:var(--loss)}
  #gameover{display:none;position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);z-index:7;
    padding:10px 18px;border-radius:10px;background:rgba(14,16,20,.9);border:1px solid var(--line);
    box-shadow:0 10px 40px rgba(0,0,0,.45);font-size:16px;font-weight:600;white-space:nowrap;pointer-events:none}
  /* random-walk replay: each landing square pops as the move goes down */
  @keyframes walkpop{
    0%{box-shadow:inset 0 0 0 4px var(--accent);}
    100%{box-shadow:inset 0 0 0 0 rgba(110,168,254,0);}}
  .sq.walkstep{animation:walkpop .30s ease-out}
  .sq img.pc{position:relative;z-index:2;width:87%;height:87%;
    filter:drop-shadow(0 2px 2px rgba(0,0,0,.30));pointer-events:none}
  .sq .dot{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
    width:30%;height:30%;border-radius:50%;background:rgba(40,50,40,.42);z-index:1;pointer-events:none}
  .sq.cap .dot{width:86%;height:86%;background:transparent;
    box-shadow:inset 0 0 0 4px rgba(40,50,40,.40)}
  .sq.playable{cursor:pointer}
  /* the attention query square: interp_plot's lens — a dark halo around a light ring */
  .sq.attq::before{content:"";position:absolute;inset:12%;border:2.5px solid var(--ring-in);
    box-shadow:0 0 0 3px var(--ring-out), inset 0 0 0 1.5px var(--ring-out);border-radius:3px;z-index:1;pointer-events:none}
  .coord{position:absolute;font-size:9px;font-family:var(--mono);color:rgba(20,24,30,.55);z-index:3}
  .coord.f{right:3px;bottom:2px} .coord.r{left:3px;top:2px}

  .controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  button,select{background:var(--panel2);color:var(--text);border:1px solid var(--line);
    border-radius:7px;padding:6px 10px;font-size:12px;font-family:inherit;cursor:pointer}
  /* the select drawn like a button, with its own caret */
  select{-webkit-appearance:none;appearance:none;padding-right:26px;background-repeat:no-repeat;
    background-position:right 9px center;background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='10' height='6'><path d='M1 1l4 4 4-4' fill='none' stroke='%238b93a3' stroke-width='1.5'/></svg>")}
  button:hover{border-color:var(--accent)}
  button.primary{background:var(--accent);color:#0a1220;border-color:var(--accent);font-weight:600}
  .lbl{font-size:12px;color:var(--muted)}

  .card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
  .card h2{margin:0 0 10px;font-size:12px;font-weight:600;color:var(--muted);
    text-transform:uppercase;letter-spacing:.6px}
  /* a heading with its "?" and buttons on the same row */
  .hrow{display:flex;align-items:center;gap:6px;margin-bottom:10px}
  .hrow h2{margin:0}

  /* elo slider */
  .elorow{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:8px}
  .eloval{font-family:var(--mono);font-size:16px;font-weight:600;color:var(--accent)}
  input[type=range]{-webkit-appearance:none;width:100%;height:5px;border-radius:4px;
    background:linear-gradient(90deg,var(--accent2),var(--accent));outline:none}
  input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:18px;height:18px;
    border-radius:50%;background:#fff;border:3px solid var(--accent);cursor:pointer;box-shadow:0 1px 4px rgba(0,0,0,.4)}
  .ticks{display:flex;justify-content:space-between;font-size:9px;color:var(--muted);
    font-family:var(--mono);margin-top:5px}
  .cmptoggle{display:block;margin-top:10px;cursor:pointer}
  #cmpbox{margin-top:8px}
  #cmpbox.hidden{display:none}
  .eloval2{font-family:var(--mono);font-size:16px;font-weight:600;color:var(--accent2)}

  /* wdl */
  .wdl{display:flex;height:22px;border-radius:6px;overflow:hidden;font-size:11px;
    font-family:var(--mono);color:#0d130d}
  .wdl div{display:flex;align-items:center;justify-content:center;min-width:0}
  .wdl .w{background:var(--win)} .wdl .d{background:#6b7480;color:#10141a} .wdl .l{background:var(--loss)}
  /* height grows with the number of rows: 2 ratings, or a clean/ablated pair, or both */
  .wdl.cmp{flex-direction:column;height:auto;gap:2px;font-size:9px}
  .wdl .wdlrow{display:flex;flex:1;min-height:20px;min-width:0;justify-content:flex-start;border-radius:4px;overflow:hidden}
  .wdltag{flex:0 0 30px;display:flex;align-items:center;padding-left:2px;
    color:var(--muted);font-family:var(--mono);background:var(--chart-bg)}

  /* policy list */
  #policy{flex:1;overflow-y:auto;min-height:0}
  .prow{display:grid;grid-template-columns:52px 1fr 52px;align-items:center;gap:10px;
    padding:4px 6px;font-size:12px}
  .prow .san{font-family:var(--mono);color:var(--text)}
  .prow .barwrap{display:block;height:18px;background:var(--chart-bg);border:1px solid var(--line);
    border-radius:10px;overflow:hidden}
  .prow .bar{display:block;height:100%;min-width:3px;border-radius:10px;
    background:linear-gradient(90deg,var(--accent),var(--accent2));transition:width .18s ease}
  .prow .pct{font-family:var(--mono);text-align:right;color:var(--muted)}
  .prow.top .san{color:var(--accent2);font-weight:700}
  .prow.top .pct{color:var(--accent2)}
  .prow.played .barwrap{box-shadow:0 0 0 2px var(--hl)}
  /* compare mode: one thin bar per rating + signed delta */
  .prow.cmp .pct{font-size:11px}
  .dualbar{display:flex;flex-direction:column;gap:2px;justify-content:center;min-width:0}
  .dualbar .bar{display:block;height:7px;min-width:2px;border-radius:4px}
  .dualbar .bar.a{background:var(--accent)}
  .dualbar .bar.b{background:var(--accent2)}
  .dualbar .bar.r{background:var(--abl)}      /* ablated policy */
  .delta.up{color:var(--accent2)} .delta.down{color:var(--loss)}

  /* architecture diagram */
  .diagram{padding:10px 12px}
  .diagram svg{display:block;width:100%;height:auto}

  /* live attention panel */
  .attctrls{display:flex;flex-direction:column;gap:8px;margin-bottom:10px}
  .chiprow{display:flex;align-items:flex-start;gap:8px}
  .chiprow .lbl{flex:0 0 46px;padding-top:4px}
  .chips{display:flex;flex:1;min-width:0;flex-wrap:wrap;gap:4px}
  /* layers and heads on an 8-column grid, which divides 8, 16, 24 and 32 heads */
  #layerChips,#headChips{display:grid;grid-template-columns:repeat(8,1fr)}
  #layerChips .chip,#headChips .chip{padding:3px 0;text-align:center}
  .chip{padding:3px 8px;font-size:11px;border:1px solid var(--line);border-radius:6px;
    background:var(--panel2);cursor:pointer;font-family:var(--mono);color:var(--text)}
  .chip:hover{border-color:var(--accent)}
  .chip.active{background:var(--accent);color:#0a1220;border-color:var(--accent);font-weight:700}
  /* single-head ablation — a toggle; its result is the red overlay on the policy chart */
  .ablrow{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-top:2px}
  .ablrow button{white-space:nowrap}
  #ablnote{flex-basis:100%}       /* its live status, on a line of its own */
  #ablnote:empty{display:none}
  .snote{font-size:11px;color:var(--muted);line-height:1.5}
  .snote b{color:var(--text)} .snote.err{color:var(--loss)} .snote .over{color:var(--loss)}
  .pvrow{display:flex;flex-wrap:wrap;gap:4px;margin-top:8px}
  .pvrow .chip{font-family:var(--mono)}
  /* strength sliders: shown while a toggle is on; 0 = removed, 1 = clean, 2 = doubled, -1 = flipped */
  .ablscale,.ablx{display:none} .ablrow.on .ablscale,.ablrow.on .ablx{display:inline-block}
  .ablscale{width:84px;vertical-align:middle;margin:0 2px 0 6px;accent-color:var(--abl)}
  .ablx{font-family:var(--mono);font-size:11px;color:var(--muted);min-width:30px}
  #ablbtn:hover{border-color:var(--abl)}
  #ablbtn.on{background:var(--abl);color:#1a0c0e;border-color:var(--abl);font-weight:700}
  .ablnote{font-size:11px;color:var(--muted)}
  .ablnote.err{color:var(--loss)}
  /* neuron panel: layer / index inputs, exact single-unit ablation toggle */
  .nctl{display:flex;gap:6px;align-items:center;flex:1;min-width:0;flex-wrap:wrap}
  .nctl input{width:54px;background:var(--chart-bg);color:var(--text);border:1px solid var(--line);
    border-radius:6px;padding:4px 6px;font-family:var(--mono);font-size:11px}
  .nctl button{padding:6px 8px}
  #nablbtn:hover{border-color:var(--abl)}
  #nablbtn.on{background:var(--abl);color:#1a0c0e;border-color:var(--abl);font-weight:700}
  /* the network diagram: one column of dots per MLP layer, click a column to pick the
     layer, a dot to pick the unit; the selected layer's dots are its most active units */
  #netsvg{display:block;width:100%;aspect-ratio:240/200;flex:0 0 auto;background:var(--chart-bg);border:1px solid var(--line);border-radius:8px}
  #netsvg .lcol{cursor:pointer}
  #netsvg .unit{cursor:pointer}
  .attset{display:flex;flex-direction:column;gap:12px}
  .attlabel{font-size:11px;color:var(--muted);margin-bottom:4px;text-align:center;font-weight:600}
  .attboard{width:100%;max-width:202px;aspect-ratio:1/1;margin:0 auto;display:grid;
    grid-template-columns:repeat(8,1fr);grid-template-rows:repeat(8,1fr);
    border:1px solid var(--line);border-radius:5px;overflow:hidden;background:#10141b}
  .attcell{cursor:pointer;position:relative}
  .attcell.q::before{content:"";position:absolute;inset:12%;border:1.5px solid var(--ring-in);
    box-shadow:0 0 0 2px var(--ring-out), inset 0 0 0 1px var(--ring-out);border-radius:2px;z-index:2;pointer-events:none}
  /* faint checkerboard over the heat so squares stay identifiable */
  .attcell::after{content:"";position:absolute;inset:0;pointer-events:none}
  .attcell.dk::after{background:rgba(0,0,0,.16)}
  .attcell.lt::after{background:rgba(255,255,255,.05)}
  .attcoord{position:absolute;z-index:1;font-size:7px;line-height:1;font-family:var(--mono);
    color:rgba(255,255,255,.9);text-shadow:0 0 2px rgba(0,0,0,.95);pointer-events:none}
  .attcoord.f{right:1px;bottom:0} .attcoord.r{left:1px;top:0}
  .fenrow{display:flex;gap:6px;margin-top:8px}
  .fenbox{flex:1;min-width:0;background:var(--chart-bg);border:1px solid var(--line);border-radius:6px;
    color:var(--text);font-family:var(--mono);font-size:11px;padding:6px 7px}
  /* side-by-side board pairs (content vs geometry) */
  .attpair{display:flex;gap:10px}
  .attpair>div{flex:1;min-width:0}
  .attpair .attboard{max-width:none}
  .attlegend{display:flex;align-items:center;gap:6px;margin-top:10px;font-size:11px;color:var(--muted);font-family:var(--mono)}
  .legbar{flex:1;height:8px;border-radius:4px;border:1px solid var(--line);
    background:linear-gradient(90deg, rgb(68,1,84), rgb(59,82,139), rgb(33,144,141), rgb(93,200,99), rgb(253,231,37))}
  .legbar.div{background:linear-gradient(90deg, rgb(64,132,234), rgb(24,28,36), rgb(244,134,58))}
  /* a "?" mark: its explanation is the tooltip (data-tip, see showTip) */
  .help{display:inline-flex;align-items:center;justify-content:center;flex:0 0 auto;width:15px;height:15px;
    border:1px solid var(--line);border-radius:50%;font-size:11px;font-weight:600;color:var(--muted);
    cursor:help;text-transform:none;letter-spacing:0}
  .help:hover{border-color:var(--accent);color:var(--text)}
  /* the one tooltip, a child of the body so that no card or drawer clips it */
  #tip{display:none;position:fixed;z-index:70;max-width:300px;padding:7px 10px;border-radius:8px;
    background:var(--panel2);border:1px solid var(--line);box-shadow:0 6px 24px rgba(0,0,0,.5);
    font-size:12px;line-height:1.5;color:var(--text);white-space:pre-line;pointer-events:none}
  /* a colour key: a swatch and its word */
  .keys{display:inline-block;white-space:nowrap}
  .key{display:inline-flex;align-items:center;gap:4px;margin-left:8px}
  .key i{width:9px;height:9px;border-radius:2px}
  .key .neg{background:rgb(64,132,234)} .key .pos{background:rgb(244,134,58)}



  /* the one bottom-docked drawer — the move microscope. It always peeks up by
     --dock; opened, it rises to the bottom edge of the board — 1.5in above the
     columns' bottom edge — while the layout above scales down to make room (both
     set by fitLayout() from the board's position). */
  .drawer{position:fixed;left:0;right:0;bottom:0;z-index:40;background:var(--panel);
    border:1px solid var(--line);border-bottom:none;border-radius:14px 14px 0 0;
    box-shadow:0 -12px 40px rgba(0,0,0,.45);padding:14px 18px;
    height:var(--drawerh, 300px);display:flex;flex-direction:column;
    transition:transform .24s ease;
    transform:translateY(calc(100% - var(--dock)))}
  .drawer.open{transform:translateY(0);z-index:41;cursor:default}
  /* grip + "pull up" affordance on each peeking window */
  .drawer::before{content:"";position:absolute;top:6px;left:50%;transform:translateX(-50%);
    width:44px;height:4px;border-radius:2px;background:var(--line)}
  .drawer:not(.open){cursor:pointer}
  .drawer:not(.open):hover{background:var(--panel2)}
  .drawer:not(.open)::after{content:"▲ pull up";position:absolute;top:9px;right:14px;
    font-size:11px;color:var(--muted)}
  /* peek face: title + a clamped hint, no close button */
  .drawer:not(.open) .mlhead{padding-right:64px}   /* room for "▲ pull up" */
  .drawer:not(.open) .mlhead>button{display:none}
  .mlhead{display:flex;align-items:center;gap:8px 14px;margin-bottom:8px;flex-wrap:wrap}
  .mltabs{display:flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
  .mltab{cursor:pointer;padding:5px 14px;font-size:13px;font-weight:600;white-space:nowrap}
  .mltab.off{color:var(--muted);background:var(--chart-bg)}
  .mltab.off:hover{color:var(--text)}
  #mlmove{font-size:16px;font-weight:700;white-space:nowrap}
  #mlmove b{color:var(--accent2);font-family:var(--mono)}
  .mlhint{font-size:12px;color:var(--muted);flex:1;min-width:160px}
  /* three sections side by side, each scrolling on its own inside the drawer's height */
  .mlbody{display:flex;gap:22px;align-items:stretch;flex:1;min-height:0}
  .mlchart{flex:1.25;min-width:0;overflow:hidden;display:flex;flex-direction:column}
  #mlsvg{width:100%;height:auto;display:block;background:var(--chart-bg);
    border:1px solid var(--line);border-radius:8px}
  .mlgridbox{flex:0 0 auto;overflow:auto;min-width:300px}
  /* grid-template-columns/rows + width are set per model in renderAblGrid so the
     heatmap has exactly num_heads columns × one row per layer (6/8/16/32 heads). */
  #ablgrid,#mpgrid{display:grid;gap:1px;margin-top:4px}
  #ablgrid .agc,#mpgrid .agc{aspect-ratio:1/1;border-radius:2px;position:relative}
  #ablgrid .agc.cell,#mpgrid .agc.cell{cursor:pointer}
  #ablgrid .agc.cell:hover,#mpgrid .agc.cell:hover{outline:1px solid var(--accent)}
  #ablgrid .agc.strong,#mpgrid .agc.strong{outline:2px solid #ff5d6c;z-index:1}
  #mpgrid .agc.cell{border-radius:50%}    /* neurons are circles, heads squares */
  /* final layer: excluded from carrier attribution — dimmed, striped */
  #ablgrid .agc.cell.excl{background:repeating-linear-gradient(45deg,#151a22,#151a22 3px,#1c222c 3px,#1c222c 6px);opacity:.5}
  #ablgrid .agl,#mpgrid .agl{display:flex;align-items:center;justify-content:center;aspect-ratio:auto;
    font-size:9px;font-family:var(--mono);color:var(--muted)}
  .mlnote{font-size:11px;color:var(--muted);margin:2px 0 4px;line-height:1.5}
  /* "Analyze many positions": the drawer's second tab, over a pool of positions */
  #mpctl{display:none;align-items:center;gap:8px;flex:1;min-width:0}
  .mpbar{display:inline-block;width:120px;height:7px;border-radius:5px;background:var(--chart-bg);
    border:1px solid var(--line);vertical-align:middle;overflow:hidden;margin-right:6px}
  .mpbar>i{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2))}
  #mpbody{display:none;gap:34px;padding:4px 12px 0}
  .mpsoon{flex:0 0 190px;display:flex;align-items:center;justify-content:center;text-align:center;
    border:1px dashed var(--line);border-radius:10px;color:var(--muted);font-size:11px;line-height:1.7;padding:12px}
  .mpunit{flex:0 0 auto;display:flex;flex-direction:column;min-height:0}
  .mpunit .attboard{margin:0}
  .mptiles{flex:1;min-width:0;display:flex;flex-direction:column;min-height:0}
  #mptilegrid{display:grid;gap:4px 10px;margin-top:4px;align-content:start}
  .mptile{cursor:pointer}
  .mptile .attboard{margin:0;max-width:none}
  .mptile:hover .attboard{border-color:var(--accent)}
  .attboard .attcell img.pc{position:absolute;inset:7%;width:86%;height:86%;z-index:1;
    filter:drop-shadow(0 0 1.2px rgba(255,255,255,.6));pointer-events:none}
  .mpempty{color:var(--muted);font-size:11px;padding-top:30px}
  #mpstrip{display:none;padding:10px 14px}
  #mpstrip .elorow{align-items:center;gap:8px;margin-bottom:6px}
  #mpstrip .nctl{flex:0 0 auto}
  #mpthumbs{display:flex;gap:6px}
  #mpthumbs .attboard{margin:0;cursor:pointer}
  #mpthumbs .on .attboard{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
  /* carrier neurons: one row per unit — name, its per-square footprint, estimate, exact */
  .mlneurons{flex:1;min-width:0;display:flex;flex-direction:column;min-height:0}
  #nrows{flex:1;min-height:0;overflow:auto;margin-top:4px}
  .nrow{display:grid;grid-template-columns:66px 28px 1fr 1fr;align-items:center;gap:8px;
    font-family:var(--mono);font-size:11px;padding:2px 0;border-bottom:1px solid var(--line);cursor:pointer}
  .nrow:hover{background:rgba(110,168,254,.07)}
  .nrow canvas{display:block;width:28px;height:28px;image-rendering:pixelated;border:1px solid var(--line);border-radius:2px;background:#10141b}
  .nrow .neg{color:#6fb3ff} .nrow .pos{color:#f0a35e} .nrow .dim{color:var(--muted)}
  .nrow.strong span:first-child{color:#ff5d6c;font-weight:700}
  /* policy rows are now clickable (open the microscope) */
  .prow{cursor:pointer;border-radius:6px}
  .prow:hover{background:rgba(110,168,254,.07)}
  .prow.lensed{background:rgba(110,168,254,.12)}
  .prow.lensed .san{color:var(--accent)}
  /* compared-move legend in the move microscope */
  .mllegend{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 6px;min-height:0}
  .mllegend:empty{display:none}
  .mlchip{font-size:11px;font-family:var(--mono);padding:2px 8px;border-radius:10px;cursor:pointer;
    border:1px solid var(--mlc,var(--line));color:var(--mlc,var(--text));background:transparent}
  .mlchip.pri{background:var(--mlc,var(--accent));color:#0a1220;font-weight:600}

  .status{font-size:12px;color:var(--muted);min-height:16px}
  .status b{color:var(--text)}
  .act{font-size:11px;color:var(--muted);font-family:var(--mono);word-break:break-all}
  .moves{font-family:var(--mono);font-size:11px;color:var(--muted);line-height:1.6;
    max-height:36px;overflow-y:auto;margin-top:8px}
  /* the moves card fills the band under the board; width:0 plus min-width:100%
     stops it from widening the board's column */
  #movescard{padding:10px 12px;width:0;min-width:100%}

  /* overlays */
  #promo,#loading{position:fixed;inset:0;background:rgba(10,12,16,.72);display:none;
    align-items:center;justify-content:center;z-index:50}
  #promo .box,#loading .box{background:var(--panel);border:1px solid var(--line);
    border-radius:12px;padding:20px;text-align:center}
  #promo .glyphs{display:flex;gap:6px;margin-top:10px}
  #promo .glyphs button{padding:8px 10px;line-height:0}
  #promo .glyphs button img{width:42px;height:42px}
  .spinner{width:26px;height:26px;border:3px solid var(--line);border-top-color:var(--accent);
    border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 12px}
  @keyframes spin{to{transform:rotate(360deg)}}
  .mlh{margin-top:6px} .mlh:empty{display:none}
  #loadsub{margin-top:8px} #loadsub:empty{display:none}

  /* a model whose tokens are not the 64 squares (body.tokmode): the board panels
     give way to a notice until a token-level view exists */
  .tokmsg{display:none;font-size:11px;color:var(--muted);line-height:1.55;background:var(--chart-bg);
    border:1px dashed var(--line);border-radius:8px;padding:10px 12px;margin-top:4px}
  body.tokmode .tokmsg{display:block}
  body.tokmode #attset, body.tokmode #neuboard{display:none}
  .nrow.nofp{grid-template-columns:66px 1fr 1fr}

  /* model picker: nothing loads until a model is chosen */
  #picker,#guide{position:fixed;inset:0;background:rgba(10,12,16,.86);display:none;
    align-items:center;justify-content:center;z-index:60}
  #picker .box,#guide .box{background:var(--panel);border:1px solid var(--line);border-radius:12px;
    padding:20px 22px;width:min(560px,92vw);max-height:86vh;overflow:auto}
  #picker h2{margin:0 0 4px;font-size:13px}
  .pkfam{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;
    letter-spacing:.6px;margin:16px 0 6px}
  .pkmodel{display:flex;flex-direction:column;align-items:flex-start;gap:2px;width:100%;
    text-align:left;margin-bottom:6px}
  .pkmodel .nm{font-weight:600;font-size:13px}
  .pkmodel .al{font-family:var(--mono);font-size:11px;color:var(--muted)}
  .pkmodel .nt{font-size:11px;color:var(--muted);word-break:break-all}
  .pkmodel:disabled{opacity:.45;cursor:not-allowed}
  .pkrow{display:flex;gap:6px;margin-top:14px}
  .pkerr{color:var(--loss);font-size:11px;margin-top:8px;white-space:pre-wrap;font-family:var(--mono)}

  /* the app guide (app_guide.md, rendered at import): same overlay as the picker */
  #guide .box{width:min(800px,92vw);font-size:13px;line-height:1.6}
  #guide h3{font-size:12px;font-weight:600;color:var(--muted);text-transform:uppercase;
    letter-spacing:.6px;margin:18px 0 6px}
  #guide p{margin:0 0 8px} #guide ul{margin:0 0 8px;padding-left:20px}
  #guide code{font-family:var(--mono);font-size:13px;background:var(--chart-bg);
    border:1px solid var(--line);border-radius:4px;padding:0 4px}
  #guideclose{float:right}
</style>
</head>
<body>
<header class="topbar">
  <h1>ChessformerLens</h1>
  <div id="modelinfo">loading model…</div>
  <div id="steerbar">
    <span class="lbl">Steering</span><span id="steerchips" style="display:contents"></span>
    <input type="range" id="steerscale" min="-2" max="3" step="0.25" value="0" title="strength of every picked write: 0 removes them, 1 is the clean model, 2 doubles them, −1 flips them">
    <span class="ablx" id="steerx">×0</span>
    <button id="steerclear" title="forget the set">Clear</button>
    <span class="help" data-tip="Every picked head or neuron has its write scaled by the slider, recomputed live in one pass (exact across layers): 0 removes them, 1 is the clean model, 2 doubles them, −1 flips them. Red bars on the policy chart are the steered policy, and the engine plays with it.">?</span>
    <span class="note" id="steernote"></span>
  </div>
  <nav class="hbtns">
    <a href="https://arxiv.org/abs/2612.09309" target="_blank" rel="noopener">Paper</a>
    <a href="https://github.com/chessformer-lens/chessformer_lens" target="_blank" rel="noopener">GitHub</a>
    <button id="guidebtn" title="how to use the app">Guide</button>
    <button id="lightbtn" title="switch between the light and the dark theme">Light</button>
    <button id="simplebtn" title="hide the interpretability panels and just play">Simple Play</button>
  </nav>
</header>
<div class="wrap">
  <div class="left">
    <div id="boardwrap">
      <div id="board"></div>
      <svg id="arrowsvg" viewBox="0 0 640 640" width="640" height="640"></svg>
      <div id="gameover"></div>
    </div>
    <div class="card" id="movescard">
      <div class="controls">
        <button class="primary" id="newbtn">New game</button>
        <button id="undobtn">← Back</button>
        <select id="color"><option value="white">You play White</option><option value="black">You play Black</option><option value="setup">Set up position</option><option value="random">Random position</option></select>
        <span class="status" id="status"></span>
      </div>
      <div class="fenrow"><input id="fenin" class="fenbox" spellcheck="false" placeholder="paste a FEN to load"><button id="fenload">Load</button></div>
      <div class="moves" id="moves">—</div>
    </div>
    <div class="card" id="mpstrip">
      <div class="elorow"><h2 style="margin:0" id="mpstriptitle">Strongest positions</h2>
        <span class="snote" id="mpstriptext" style="flex:1"></span>
        <div class="nctl"><button id="mpprev" title="previous position">◀</button><button id="mpnext" title="next position">▶</button><button id="mpback">↩ back to the game</button></div></div>
      <div id="mpthumbs"></div>
    </div>
  </div>

  <div class="right">
    <div class="card">
      <div class="elorow">
        <h2 style="margin:0">Rating</h2>
        <span class="eloval" id="eloval">1500</span>
      </div>
      <input type="range" id="elo" min="600" max="2800" step="25" value="1500">
      <div class="ticks"><span>600</span><span>1100</span><span>1600</span><span>2100</span><span>2800</span></div>
      <label class="lbl cmptoggle"><input type="checkbox" id="cmpchk"> compare with a second rating</label>
      <div id="cmpbox" class="hidden">
        <div class="elorow"><span class="lbl">second rating</span><span class="eloval2" id="cmpval">1100</span></div>
        <input type="range" id="cmpelo" min="600" max="2800" step="25" value="1100">
      </div>
    </div>

    <div class="card" id="searchcard" style="display:none">
      <div class="elorow">
        <h2 style="margin:0" id="searchtitle">Search</h2>
        <div class="chips" id="nodeChips" style="flex:0 0 auto" title="root visits to spend"></div>
      </div>
      <div class="ablrow"><button class="primary" id="searchbtn">Search</button>
        <span class="snote" id="searchstat"></span></div>
      <div class="snote" id="searchnote" style="margin-top:6px">what Leela's search makes of this policy</div>
      <div class="pvrow" id="pvrow"></div>
      <div class="ablrow" id="pvbackrow" style="display:none;margin-top:8px">
        <button id="pvback">↩ back to the game</button>
        <span class="snote">browsing the principal variation</span></div>
    </div>

    <div class="card">
      <h2 id="wdltitle">Win / Draw / Loss · side to move</h2>
      <div class="wdl" id="wdl"><div class="w" style="width:33%">—</div><div class="d" style="width:34%"></div><div class="l" style="width:33%"></div></div>
      <div class="snote mlh" id="mlh"></div>
    </div>

    <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:0">
      <div class="hrow"><h2 id="poltitle">Policy over legal moves</h2><span class="help" data-tip="Click a move to analyze it in the drawer below. Click up to 4 moves to compare them.">?</span></div>
      <div id="policy"></div>
      <div class="act" id="actfile" style="margin-top:4px"></div>
    </div>
  </div>

  <div class="arch">
    <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:0;overflow:auto">
      <div class="hrow"><h2>Live attention · this position</h2><span class="help" data-tip="Click a square to set the query. A query's 64 weights (one per key square) sum to 1.">?</span></div>
      <div class="attctrls">
        <div class="chiprow"><span class="lbl">Layer</span><div class="chips" id="layerChips"></div></div>
        <div class="chiprow"><span class="lbl">Head</span><div class="chips" id="headChips"></div></div>
        <div class="ablrow" id="ablrow"><button id="ablbtn">Ablate / steer this head</button><input type="range" class="ablscale" id="ablscale" min="-2" max="3" step="0.25" value="0" title="strength of the head's write: 0 removes it, 1 is the clean model, 2 doubles it, −1 flips it"><span class="ablx" id="ablx">×0</span><span class="help" data-tip="Removes this head's exact residual write. The policy chart shows the result as red bars.">?</span><span class="ablnote" id="ablnote"></span></div>
      </div>
      <div class="tokmsg" id="attmsg">Attention view not available yet for this model: its stream
        is not the 64 squares alone. Board views for its square tokens are planned. Head
        ablation and the causal-heads grid still work, and eng.attention()
        returns the full matrices in a notebook.</div>
      <div class="attset" id="attset">
        <div class="attpair">
          <div><div class="attlabel">semantic attention (QKᵀ) </div><div class="attboard" id="att_qk"></div></div>
          <div id="att_gab_box"><div class="attlabel" id="att_gab_lbl">geometric attention (GAB) </div><div class="attboard" id="att_gab"></div></div>
        </div>
        <div><div class="attlabel" id="att_sum_lbl">final head attention matrix (scaled softmax(QKᵀ + GAB)) </div><div class="attboard" id="att_sum"></div></div>
        <div>
          <div class="attlegend" style="margin-top:0"><span>0</span><div class="legbar"></div><span>max</span></div>
        </div>
      </div>
    </div>
  </div>

  <div class="neur">
    <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:0;overflow:auto">
      <div class="hrow"><h2>Neurons · this position</h2><span class="help" data-tip="Columns are MLP layers, top to bottom is neuron 0 … N−1. Dots are the layer's most active neurons here, and the lit one is the selected neuron (ringed: causal neurons of the analyzed move). Click a dot, click a height, or flip with ◀ ▶.">?</span></div>
      <svg id="netsvg" viewBox="0 0 240 200"></svg>
      <div class="attctrls" style="margin-top:10px">
        <div class="chiprow"><span class="lbl">Layer</span>
          <div class="nctl"><button id="lprev" title="previous layer">◀</button><input id="nlayer" type="number" min="0" value="0"><button id="lnext" title="next layer">▶</button></div></div>
        <div class="chiprow"><span class="lbl">Neuron</span>
          <div class="nctl"><button id="nprev" title="previous neuron">◀</button><input id="nidx" type="number" min="0" value="0"><button id="nnext" title="next neuron">▶</button></div></div>
        <div class="ablrow" id="nablrow"><button id="nablbtn">Ablate / steer this neuron</button><input type="range" class="ablscale" id="nablscale" min="-2" max="3" step="0.25" value="0" title="strength of the neuron's write: 0 removes it, 1 is the clean model, 2 doubles it, −1 flips it"><span class="ablx" id="nablx">×0</span><span class="help" id="nablq">?</span></div>
        <div class="ablnote" id="nablnote"></div>
        <div class="ablrow"><button id="mpwhere">Where else does it fire? ▸</button></div>
      </div>
      <div class="tokmsg" id="neumsg">Per-square activation view not available yet for this
        model: its stream is not the 64 squares alone. Picking and ablating a neuron still work.</div>
      <div id="neuboard">
        <div><div class="attlabel" id="nlabel">L0·n0 · activation per square</div><div class="attboard" id="att_neuron"></div></div>
        <div class="attlegend"><span>−</span><div class="legbar div"></div><span>+</span><span class="help" data-tip="What this neuron fires on, square by square.">?</span></div>
      </div>
    </div>
  </div>
</div>

<div id="mlens" class="drawer">
  <div class="mlhead">
    <span class="mltabs"><span class="mltab" id="mltitle">Analyze one move</span><span class="mltab off" id="mptitle">Analyze many positions</span></span>
    <span id="mlmove"></span>
    <span id="mpctl"><select id="mppool"><option value="ordinary">1,000 ordinary positions</option><option value="game">this game</option><option value="fens">a file of FENs…</option></select><input type="file" id="mpfile" accept=".txt,.fen,.fens,.csv" style="display:none">
      <button class="primary" id="mpscan">Scan</button><button id="mpgo" style="display:none">Continue</button><button id="mpstop" style="display:none">Stop</button>
      <span class="mlhint" id="mpstat"></span></span>
    <span class="mlhint" id="mlhint">click a move in the policy list</span>
    <button id="steerpick" title="while on, clicking a head cell or a neuron row adds it to the steer set (shift+click always does)">Pick for steering</button>
    <button id="mlclose">✕ close</button>
  </div>
  <div class="mlbody" id="mpbody">
    <div class="mlgridbox" id="mpgridbox">
      <div class="attlabel"><span id="mpgridlabel">top neurons · mean peak activation</span> <span class="help" data-tip="Each layer's strongest neurons over the scanned positions. Brighter is a higher mean peak activation (raw). Click a cell to open that neuron.">?</span></div>
      <div class="mlnote" id="mpnote">scan a pool to rank its neurons</div>
      <div id="mpgrid"></div>
      <div class="attlegend" id="mpgridlegend" style="display:none"><span>0</span><div class="legbar"></div><span id="mpgridmax">max</span></div>
    </div>
    <div class="mpunit" id="mpunit">
      <div class="attlabel" id="mpunitlabel">mean activation per square</div>
      <div class="attboard" id="mpavg"></div>
      <div class="attlegend" id="mpavglegend" style="display:none;margin-top:4px"><span>−</span><div class="legbar div"></div><span>+</span></div>
      <div class="mlnote" id="mpstats"></div>
    </div>
    <div class="mptiles">
      <div class="attlabel" id="mptileslabel">its strongest positions · click one to see it in every panel</div>
      <div id="mptilegrid"></div>
    </div>
    <div class="mpsoon">Sparse autoencoder<br>features<br><br>coming soon…</div>
  </div>
  <div class="mlbody" id="mlbody">
    <div class="mlchart">
      <div class="attlabel" id="mllenslbl">logit lens · the move's logit read off the residual stream at every depth</div>
      <div class="mllegend" id="mllegend"></div>
      <svg id="mlsvg" viewBox="0 0 660 222"></svg>
    </div>
    <div class="mlgridbox" id="mlgridbox">
      <div class="attlabel">causal heads · Δlogit = ablated − clean <span class="help" data-tip="Every head ablated in turn. Blue heads support the move (removing them lowers its logit), orange heads suppress it. The last layer is excluded. Click a cell to open that head, shift+click to add it to the steer set.">?</span></div>
      <div class="mlnote" id="mlnote"></div>
      <div id="ablgrid"></div>
    </div>
    <div class="mlneurons" id="mlneurons">
      <div class="attlabel">causal neurons · Δlogit ≈ −∂logit/∂h · h <span class="help" id="nq">?</span></div>
      <div class="mlnote" id="nnote"></div>
      <div id="nrows"></div>
    </div>
  </div>
</div>

<div id="loading"><div class="box"><div class="spinner"></div><div id="loadtext">Loading model…</div><div class="sub" id="loadsub"></div></div></div>
<div id="picker"><div class="box">
  <h2>Choose a model</h2>
  <div class="sub">nothing loads until you pick one · launch as <b>chessformer_lens &lt;alias&gt;</b> to skip this</div>
  <div id="pickerlist"></div>
  <div class="pkrow"><input id="pickerin" class="fenbox" spellcheck="false" placeholder="or type an alias, an lc0 .pb.gz path, a Hugging Face repo id"><button id="pickerload">Load</button></div>
  <div class="pkerr" id="pickererr"></div>
</div></div>
<div id="guide"><div class="box">
  <button id="guideclose" title="close (Escape)">✕</button>
  <h2>App guide</h2>
  __GUIDE_HTML__
</div></div>
<div id="promo"><div class="box"><div>Promote to</div><div class="glyphs" id="promoglyphs"></div></div></div>
<div id="tip"></div>

<script>
const FILES=['a','b','c','d','e','f','g','h'];
const PIECE_URI=__PIECE_URI__;   // symbol ('P'..'k') -> svg data URI
const $=id=>document.getElementById(id);
document.head.insertAdjacentHTML('beforeend', `<link rel="icon" href="${PIECE_URI.N}">`);
function pieceImg(sym){ const i=document.createElement('img');
  i.className='pc'; i.src=PIECE_URI[sym]; i.alt=sym; i.draggable=false; return i; }

let API=null, cur=null, orient='white', sel=null, busy=false;
let elo=1500, temp=1, pendingPromo=null, MODEL_INFO=null, setupMode=false;
let simple=false;
let light=false;       // the light theme (see setLight)      // simple play: the interp panels are hidden and never asked for (see setSimple)
// false for a model whose tokens are not the 64 squares: the board panels
// (attention, neuron activation, carrier footprints) show a notice instead
let IS_BOARD=true;
const MP_NO_SCAN='the scan needs a model whose tokens are the 64 squares';
let cmpOn=false, cmpElo=1100;
const START_FEN='rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

const sleep=ms=>new Promise(r=>setTimeout(r,ms));
// the colour key of every signed Δ on the page: blue supports the move, orange suppresses it
const KEY='<span class="keys"><span class="key"><i class="neg"></i>supports</span><span class="key"><i class="pos"></i>suppresses</span></span>';

/* ---- tooltips: one element on the body, shown for a "?" mark's data-tip and,
   after a short wait, for any title="" (which it takes over from the browser) ---- */
let tipEl=null, tipTimer=null;
function showTip(el){
  const tip=$('tip'), r=el.getBoundingClientRect();
  tip.textContent=el.dataset.tip;
  tip.style.left='0px'; tip.style.top='0px';     // measured at full width, not in the strip right of the last tooltip
  tip.style.display='block';
  let top=r.bottom+6;
  if(top+tip.offsetHeight>window.innerHeight-6) top=r.top-tip.offsetHeight-6;    // no room below: above
  const left=r.left+r.width/2-tip.offsetWidth/2;
  tip.style.left=Math.max(6, Math.min(window.innerWidth-tip.offsetWidth-6, left))+'px';
  tip.style.top=Math.max(6, top)+'px';
}
function hideTip(){ clearTimeout(tipTimer); tipEl=null; $('tip').style.display='none'; }
document.addEventListener('mouseover', e=>{
  const el=e.target.closest('[data-tip],[title]');
  if(el===tipEl) return;
  hideTip();
  if(!el) return;
  tipEl=el;
  if(el.title){ el.dataset.tip=el.title; el.removeAttribute('title'); }
  if(!el.dataset.tip) return;
  tipTimer=setTimeout(()=>showTip(el), el.classList.contains('help') ? 0 : 400);
});
document.addEventListener('mousedown', hideTip);
// shift+click picks a head or neuron for steering: keep the browser from selecting text with it
document.addEventListener('mousedown', e=>{ if(e.shiftKey && e.target.closest('#ablgrid,#nrows')) e.preventDefault(); });
const EXTRA=144;       // 1.5in at 96dpi: how far the side columns run below the board (fitLayout)
const RAISE=96;        // 1in: how far above the board's bottom edge the opened drawer reaches

/* ---- wait for the python bridge, then boot (poll; don't rely on the event) ---- */
let booted=false, booting=false, waitN=0;
window.addEventListener('pywebviewready', tryBoot);
function showLoading(msg, sub=''){
  $('loadtext').textContent=msg;
  $('loadsub').innerHTML=sub;
  $('loading').style.display='flex';
}
// the loading screen's text for one info() poll: the weights download, when one is running
function showLoadProgress(info){
  const name=info.target||'model', d=info.download||{};
  if(d.total){
    const mb=bytes=>(bytes/1e6).toFixed(0), done=Math.min(d.done, d.total);
    showLoading(`Downloading ${name} weights`,
      `<span class="mpbar"><i style="width:${100*done/d.total}%"></i></span>${mb(done)} / ${mb(d.total)} MB`);
  } else if('done' in d) showLoading(`Downloading ${name} weights…`);
  else showLoading(`Loading ${name}…`);
}
function tryBoot(){
  if(booted || booting) return;
  if(window.pywebview && window.pywebview.api){ boot(); return; }
  if(++waitN===1) showLoading('Connecting to Python bridge…');
  if(waitN>120){ showLoading('Bridge not connecting — check the terminal for errors.'); return; }
  setTimeout(tryBoot,100);
}
showLoading('Starting…');
tryBoot();
fitLayout();

async function boot(){
  if(booted || booting) return;
  booting=true;
  try{
    API = window.pywebview.api;
    let info = await API.info(), pickErr = null;
    // No default model: when none was named, or the named one fails to load,
    // the picker asks. One model per launch.
    for(;;){
      if(info.needs_model || pickErr){ info = await pickModel(pickErr); pickErr = null; }
      showLoadProgress(info);
      let idle=0;       // polls with no load running: a download can take minutes, a stalled bridge should not
      while(!info.ready && !info.error && idle<25){
        await sleep(400);
        info = await API.info();
        showLoadProgress(info);
        if(info.loading) idle=0; else idle++;
      }
      if(info.ready) break;
      if(info.error){ pickErr = 'Model failed to load:\n'+info.error; continue; }
      showLoading('Model load timed out — check the terminal.'); return;
    }
    MODEL_INFO = info;
    setModelInfo();
    ensureAttUi(info);
    if(info.steer){ steerSet=info.steer; steerScale=0; renderSteerBar(); }
    if(info.simple) setSimple(true);
    console.log('[lens] bridge ready', info);
    $('loading').style.display='none';
    fitLayout();
    booted=true;
    await newGame();
    if(!simple && cur.policy && cur.policy.length) openMoveLens(cur.policy[0].uci, cur.policy[0].san, true);
  }catch(e){
    showLoading('Bridge error: '+(e && e.message ? e.message : e));
    setTimeout(tryBoot, 500);
  }finally{
    booting=false;
  }
}

/* ---- model picker: every registered model, grouped by family ---- */
let pickResolve=null;
async function pickModel(err){
  $('loading').style.display='none';
  $('pickererr').textContent = err || '';
  const list=$('pickerlist'); list.innerHTML='';
  let r={models:[]};
  try{ r = await API.models(); }catch(e){ r={models:[], error:String(e)}; }
  if(r.error) $('pickererr').textContent = (err ? err+'\n' : '') + r.error;
  let fam=null;
  for(const m of (r.models||[])){
    if(m.family!==fam){
      fam=m.family;
      const h=document.createElement('div'); h.className='pkfam'; h.textContent=fam; list.appendChild(h);
    }
    const b=document.createElement('button'); b.className='pkmodel'; b.disabled=!m.available;
    const nm=document.createElement('span'); nm.className='nm'; nm.textContent=m.display_name;
    const al=document.createElement('span'); al.className='al';
    al.textContent=[m.alias, ...(m.aliases||[])].join(', ');
    b.append(nm, al);
    if(m.note){ const nt=document.createElement('span'); nt.className='nt'; nt.textContent=m.note; b.appendChild(nt); }
    b.onclick=()=>chooseModel(m.alias);
    list.appendChild(b);
  }
  $('picker').style.display='flex';
  return new Promise(res=>{ pickResolve=res; });
}
async function chooseModel(alias){
  if(!alias || !API) return;
  $('pickererr').textContent='';
  if(steerSet.length){ steerSet=[]; renderSteerBar(); ablData=null; ablKey=null; }   // its heads may not exist on the new model
  let info;
  try{ info = await API.load_model(alias); }
  catch(e){ info = {error: 'Could not load '+alias+': '+(e && e.message ? e.message : e)}; }   // a public server refuses load_model
  if(info.error && !info.loading){ $('pickererr').textContent = info.error; return; }
  $('picker').style.display='none';
  const r=pickResolve; pickResolve=null;
  if(r) r(info);
}
$('pickerload').onclick=()=>chooseModel($('pickerin').value.trim());
$('pickerin').addEventListener('keydown', e=>{ if(e.key==='Enter') chooseModel($('pickerin').value.trim()); });

function setModelInfo(){
  if(!MODEL_INFO) return;
  const i=MODEL_INFO;
  IS_BOARD = i.is_board !== false;
  document.body.classList.toggle('tokmode', !IS_BOARD);
  // the many-positions scan reads the 64 square tokens, so it is off on any other model
  $('mpscan').disabled = !IS_BOARD; $('mpwhere').disabled = !IS_BOARD;
  if(!IS_BOARD) $('mpstat').textContent = MP_NO_SCAN;
  else if($('mpstat').textContent === MP_NO_SCAN) $('mpstat').textContent = '';
  const shape = `${i.num_blocks||8} layers × ${i.num_heads||8} heads × ${i.dim_vit||256}d`+
    (IS_BOARD ? '' : ` · ${i.n_tokens} tokens`) + ` · ${i.device||'cpu'}`;
  const name = document.createElement('b'); name.textContent = i.alias||i.target||'model';
  const info = $('modelinfo'); info.innerHTML = '';
  info.append(name, shape);
  info.title = name.textContent + ' · ' + shape;   // the whole line, when a narrow window cuts it short
  // A model with no rating input (Leela BT4) gets no rating card: the engine
  // ignores the value, so the slider and the second-rating compare would be
  // dead controls. Everything else on the page is derived from the engine.
  const eloCard = $('elo').closest('.card');
  if(eloCard) eloCard.style.display = (i.conditioning === false) ? 'none' : '';
  setupSearchUi(i);
  // a scalar value head has no win/draw/loss split: the card shows its expected score
  $('wdltitle').textContent = i.value_kind==='scalar' ? 'Expected score · side to move'
                                                       : 'Win / Draw / Loss · side to move';
  $('nablq').dataset.tip = `Removes this neuron's exact write on every ${IS_BOARD?'square':'token'}. The policy chart shows the result as red bars.`;
  $('nq').dataset.tip = 'Every MLP neuron scored in one backward pass: Δ is the first-order effect of removing it on the move\'s logit, '+
    'and the top ones are then measured exactly. Blue supports the move, orange suppresses it. '+
    (IS_BOARD ? 'The mini-board shows where on the board it acts. '
              : 'Per-square footprints are not available yet for this model (its tokens are not board squares). ')+
    'The last layer is excluded, as in the head grid. Click a row to open it in the neuron panel, shift+click to add it to the steer set.';
  // an action-value model has no policy head to read a layer through: say so over its curve
  $('mllenslbl').textContent = (i.caps && i.caps.policy === 'win_prob')
    ? "logit lens · not available for this model (no policy head; one move's win probability per sequence)"
    : "logit lens · the move's logit read off the residual stream at every depth";
}
function modelName(){ return (MODEL_INFO && (MODEL_INFO.alias||MODEL_INFO.target)) || 'The engine'; }

/* ---- controls ---- */
$('newbtn').onclick = ()=>{ if(!busy) newGame(); };
$('undobtn').onclick = ()=>{ if(!busy) doUndo(); };
function syncModeSelect(){
  $('color').value = setupMode ? 'setup'
    : (cur && cur.human_color==='black' ? 'black' : 'white');
}
$('color').addEventListener('change', ()=>{
  if(busy){ syncModeSelect(); return; }
  const v = $('color').value;
  if(v==='random') doRandom();        // an action, not a mode — it lands on 'setup'
  else if(v==='setup') enterSetup();
  else if(setupMode) resumeFrom(v);   // leaving set-up: play on from THIS position
  else newGame();                     // white<->black mid-game: start over
});
$('fenload').onclick = ()=>{ if(!busy) doSetFen($('fenin').value.trim()); };
/* A random position is a short self-play walk (bridge.random_position),
   and the walk comes back as frames so we can replay it: the board rockets
   through the game, then eases into the position you are handed. */
const WALK_MS=2000;     // budget for the fast part, whatever the walk's length
async function doRandom(){
  if(!API || busy) return;
  sel=null; busy=true; setupMode=true; pvIndex=null; mpBrowse=null; renderStrip();
  syncModeSelect();          // the walk leaves you in set-up mode; show that now
  setStatus('rolling a position…');
  let r;
  try{ r = await API.random_position(elo); }
  catch(e){ busy=false; setStatus('⚠ random position failed — see console');
            console.warn('[lens] random_position failed', e); return; }
  if(!r || r.error){ busy=false; setStatus('⚠ '+((r&&r.error)||'random position failed')); return; }
  await playWalk(r);
  cur=r; sel=null; renderBoard(); renderMoves();
  busy=false;
  await advance();
}
async function playWalk(final){
  const fr = final.walk || [];
  if(!fr.length) return;
  const step = Math.min(90, Math.max(26, Math.round(WALK_MS/fr.length)));
  // start from the initial position so the whole game plays out in front of you
  cur = {...final, fen:START_FEN, last_move:null, in_check:false,
         san_history:[], legal_moves:[], game_over:false};
  renderBoard(); renderMoves();
  await sleep(step);
  for(let i=0;i<fr.length;i++){
    const f=fr[i], left=fr.length-1-i;
    cur = {...final, fen:f.fen, last_move:f.last_move, in_check:f.in_check,
           san_history:fr.slice(0,i+1).map(x=>x.san), legal_moves:[], game_over:false};
    renderBoard(); renderMoves(); flashSquare(f.last_move.slice(2,4));
    setStatus(`self-play walk · ${Math.floor(i/2)+1}${i%2?'…':'.'} ${f.san}`);
    // decelerate over the last few plies so the final position registers
    await sleep(left<4 ? step + (4-left)*70 : step);
  }
}
function flashSquare(name){
  const el=$('board').querySelector(`[data-sq="${name}"]`);
  if(!el) return;
  el.classList.remove('walkstep'); void el.offsetWidth; el.classList.add('walkstep');
}
async function enterSetup(){
  if(!API || busy) return;
  setupMode=true;
  sel=null;
  cur = await API.analyze();
  renderBoard(); renderMoves();
  await advance();
}
async function resumeFrom(hc){
  if(!API || busy) return;
  sel=null; busy=true; setupMode=false;
  cur = await API.resume(hc);
  orient = (hc==='black') ? 'black' : 'white';
  renderBoard(); renderMoves(); relabelAttCoords();
  busy=false;
  await advance();
}
async function doSetFen(fen){
  if(!API || busy || !fen) return;
  sel=null; pvIndex=null; mpBrowse=null; renderStrip();
  const r = await API.set_fen(fen);
  if(r.error){ setStatus('⚠ '+r.error); return; }
  cur=r; $('color').value='setup'; setupMode=true;
  renderBoard(); renderMoves();
  await advance();
}
async function freeEdit(from, to){
  if(busy) return;
  busy=true;
  cur = await API.edit_square(from, to);
  renderBoard(); renderMoves();
  busy=false;
  await advance();
}
// set-up mode's piece cycle: double-clicking an empty square puts a white pawn there and
// starts it, each click on that square then shows the next piece, and a click anywhere else
// stops it on the piece showing. It lasts only while the position is the one it left, so
// any other change to the board (a new game, a FEN, a move) ends it.
let cycle=null;        // {sq, fen}: the cycling square and the position after its last step
function cyclingAt(name){ return cycle!==null && cycle.sq===name && cur && cur.fen===cycle.fen; }
async function cycleStep(name){
  busy=true;
  cur = await API.cycle_square(name);
  cycle = {sq:name, fen:cur.fen};
  renderBoard(); renderMoves();
  busy=false;
}
// the double-click: a piece is taken off, an empty square starts the cycle. The two
// single clicks before it only selected and deselected. On the cycling square it is just
// two quick clicks, already counted as two steps, so it is ignored.
async function dblonSquare(name){
  if(busy || !cur || !setupMode || cyclingAt(name)) return;
  sel=null; cycle=null;
  if(pieceColorAt(name)){ await freeEdit(name, null); return; }
  await cycleStep(name);
}
$('elo').addEventListener('input', e=>{
  elo = +e.target.value; $('eloval').textContent = elo;
  scheduleProbe();
});

let probeTimer=null;
function scheduleProbe(){
  clearTimeout(probeTimer);
  probeTimer=setTimeout(probe, 180);   // debounce slider -> re-evaluate same position
}
async function probe(){
  if(!API || busy || !cur || cur.game_over || !cur.human_to_move) return;
  if(cmpOn){
    await refreshCompare();
  } else {
    const want=`${cur.fen}|${elo}`;
    const d = await API.policy(elo, true);
    if(d.error) return;
    if(busy || !cur || want!==`${cur.fen}|${elo}`) return;   // a move or another rating came first
    cur = d; renderPolicy(d.policy, d.wdl, d.activation_file, null, d.mlh, d.value); renderBoard();
  }
  updateAttention(); updateMoveLens();
}

async function newGame(){
  sel=null; busy=true; setupMode=false; pvIndex=null; mpBrowse=null; renderStrip();
  let hc = $('color').value; if(hc==='setup'){ hc='white'; $('color').value='white'; }
  cur = await API.new_game(hc);
  orient = (hc==='black') ? 'black' : 'white';
  renderBoard(); renderMoves(); setModelInfo(); relabelAttCoords();
  busy=false;
  await advance();
}

async function doUndo(){
  if(busy || !API || !cur || !cur.ply) return;
  sel=null;
  cur = await API.undo();
  renderBoard(); renderMoves();
  await advance();
}

/* ---- main loop ---- */
async function advance(){
  // show policy for whoever is to move; if it's the engine's turn, let it reply
  if(cur.game_over){ finishUI(); return; }
  busy=true;
  try{
    if(!simple){      // the human side's policy only feeds the chart, hidden in simple play
      const d = await API.policy(elo, true);
      if(!d || d.error) throw new Error((d && d.error) || 'no reply');
      cur = d; renderBoard();
      renderPolicy(d.policy, d.wdl, d.activation_file, null, d.mlh, d.value);
    }
    setStatus();
    if(cur.engine_to_move){
      setStatus(`${modelName()} (${cur.turn}) is thinking…`);
      await sleep(1500);
      const r = steerSet.length ? await API.engine_move(elo, temp, steerSet, steerScale) : await API.engine_move(elo, temp);
      if(!r || r.error) throw new Error((r && r.error) || 'no reply');
      cur = r; renderBoard(); renderMoves();
      renderPolicy(r.engine_policy, r.engine_wdl, r.activation_file,
                   r.engine_move && r.engine_move.uci, r.engine_mlh, r.engine_value);
      if(!r.game_over && !simple){
        const h = await API.policy(elo, true);
        if(!h || h.error) throw new Error((h && h.error) || 'no reply');
        cur = h; renderBoard();
        renderPolicy(h.policy, h.wdl, h.activation_file, null, h.mlh, h.value);
      }
    }
  }catch(e){
    // the last good position stays up and the controls work again
    console.warn('[lens] advance failed', e);
    busy=false; setStatus('⚠ '+e.message); return;
  }
  busy=false;
  setStatus();
  renderSearch();
  if(cmpOn && !cur.game_over && cur.human_to_move) await refreshCompare();
  updateAttention(); updateMoveLens();
  if(cur.game_over) finishUI();
}

/* ---- board rendering ---- */
function parseFen(fen){
  const map={}; const rows=fen.split(' ')[0].split('/');
  for(let r=0;r<8;r++){ let file=0; for(const ch of rows[r]){
    if(/\d/.test(ch)) file+=+ch;
    else { map[FILES[file]+(8-r)]=ch; file++; }
  }}
  return map;
}
function sqName(row,col){
  return orient==='white' ? FILES[col]+(8-row) : FILES[7-col]+(row+1);
}
function legalTargets(from){
  if(!cur||!cur.legal_moves) return {};
  const t={};
  for(const m of cur.legal_moves) if(m.slice(0,2)===from){ t[m.slice(2,4)]=true; }
  return t;
}
function renderBoard(){
  const board=$('board'); board.innerHTML='';
  const pieces = cur ? parseFen(cur.fen) : {};
  const last = cur && cur.last_move ? [cur.last_move.slice(0,2),cur.last_move.slice(2,4)] : [];
  const targets = (sel && !setupMode) ? legalTargets(sel) : {};
  // the attention query ring: an interp mark, so not in simple play
  const hlSq = (IS_BOARD && !simple) ? (attQueryReal || null) : null;
  // checkmate: the side to move is the mated one
  const mate = cur && cur.game_over && cur.termination==='CHECKMATE';
  let matedKing=null;
  if(mate && cur.turn==='white') matedKing='K';
  else if(mate) matedKing='k';
  for(let row=0;row<8;row++) for(let col=0;col<8;col++){
    const name=sqName(row,col);
    const fileIdx=FILES.indexOf(name[0]), rankNum=+name[1];
    const isLight=(fileIdx+rankNum)%2===0;
    const d=document.createElement('div');
    d.className='sq '+(isLight?'light':'dark');
    d.dataset.sq=name;
    if(last.includes(name)) d.classList.add('lastmove');
    if(sel===name || cyclingAt(name)) d.classList.add('sel');
    if(name===hlSq) d.classList.add('attq');
    if(cur && (cur.human_to_move || setupMode)) d.classList.add('playable');
    const pc=pieces[name];
    if(pc){ d.appendChild(pieceImg(pc)); }
    if(pc && pc===matedKing) d.classList.add('mated');
    if(targets[name]){
      const dot=document.createElement('span'); dot.className='dot'; d.appendChild(dot);
      if(pc) d.classList.add('cap');
    }
    // edge coordinates
    if(col===0){const c=document.createElement('span');c.className='coord r';c.textContent=name[1];d.appendChild(c);}
    if(row===7){const c=document.createElement('span');c.className='coord f';c.textContent=name[0];d.appendChild(c);}
    d.onclick=()=>onSquare(name);
    d.ondblclick=()=>dblonSquare(name);
    board.appendChild(d);
  }
  drawArrow();
  const banner=$('gameover');
  if(mate && cur.turn==='white') banner.textContent='Checkmate · Black wins';
  else if(mate) banner.textContent='Checkmate · White wins';
  else if(cur && cur.game_over) banner.textContent='Draw · '+(cur.termination||'').toLowerCase().replace(/_/g,' ');
  if(cur && cur.game_over) banner.style.display='block';
  else banner.style.display='none';
}

/* ---- last-move arrow on the SVG overlay above the board ---- */
function sqCenter(name){
  const f=FILES.indexOf(name[0]), r=+name[1];
  const col = orient==='white' ? f : 7-f;
  const row = orient==='white' ? 8-r : r-1;
  return [(col+.5)*80,(row+.5)*80];   // 640px board, 80px squares
}
function drawArrow(){
  const svg=$('arrowsvg'); if(!svg) return;
  svg.innerHTML='';
  if(!cur || !cur.last_move) return;
  const [x1,y1]=sqCenter(cur.last_move.slice(0,2)), [x2,y2]=sqCenter(cur.last_move.slice(2,4));
  const dx=x2-x1, dy=y2-y1, len=Math.hypot(dx,dy); if(len<8) return;
  const ux=dx/len, uy=dy/len, px=-uy, py=ux;
  const head=15, sx=x1+ux*13, sy=y1+uy*13, hx=x2-ux*8, hy=y2-uy*8;
  const bx=hx-ux*head, by=hy-uy*head;
  const ns='http://www.w3.org/2000/svg';
  const g=document.createElementNS(ns,'g');
  g.setAttribute('fill','#f5d56b'); g.setAttribute('opacity','0.75');
  const line=document.createElementNS(ns,'line');
  line.setAttribute('x1',sx); line.setAttribute('y1',sy);
  line.setAttribute('x2',bx); line.setAttribute('y2',by);
  line.setAttribute('stroke','#f5d56b'); line.setAttribute('stroke-width','9');
  line.setAttribute('stroke-linecap','round');
  const tri=document.createElementNS(ns,'polygon');
  tri.setAttribute('points',`${hx},${hy} ${bx+px*9},${by+py*9} ${bx-px*9},${by-py*9}`);
  g.appendChild(line); g.appendChild(tri); svg.appendChild(g);
}

/* ---- click-to-move ---- */
function pieceColorAt(name){
  if(!cur) return null; const pc=parseFen(cur.fen)[name];
  if(!pc) return null; return pc===pc.toUpperCase()?'white':'black';
}
function canMove(color){
  if(!color || !cur) return false;
  return cur.human_color==='both' ? color===cur.turn : color===cur.human_color;
}
function realToCanon(name, turn){
  const file=FILES.indexOf(name[0]); let rank0=(+name[1])-1;
  if(turn==='black') rank0=7-rank0;   // apply the side-to-move board mirror
  return rank0*8+file;
}
async function onSquare(name){
  if(busy || !cur) return;
  if(setupMode){
    if(cyclingAt(name)){ await cycleStep(name); return; }       // the cycle: the next piece
    if(cycle!==null){
      // a click elsewhere stops the cycle; the policy (skipped while cycling) catches up.
      // not awaited, so a double-click that follows is not blocked by it
      cycle=null; renderBoard();
      if(!simple) probe();
    }
    if(sel===null){ if(pieceColorAt(name)){ sel=name; renderBoard(); } return; }
    if(name===sel){ sel=null; renderBoard(); return; }   // click selected square again = deselect
    await freeEdit(sel, name); sel=null; return;
  }
  if(!cur.human_to_move) return;
  if(sel===null){
    if(canMove(pieceColorAt(name)) && legalMovesFrom(name).length){ sel=name; renderBoard(); }
    return;
  }
  if(name===sel){ sel=null; renderBoard(); return; }
  if(canMove(pieceColorAt(name)) && legalMovesFrom(name).length){ sel=name; renderBoard(); return; }
  // attempt sel -> name
  const base=sel+name;
  const promos=cur.legal_moves.filter(m=>m.length>4 && m.slice(0,4)===base);
  if(promos.length){ askPromo(base, promos); return; }
  if(cur.legal_moves.includes(base)){ await doHuman(base); }
  else { sel=null; renderBoard(); }
}
function legalMovesFrom(from){ return cur.legal_moves.filter(m=>m.slice(0,2)===from); }

async function doHuman(uci){
  busy=true; const prev=sel; sel=null;
  let r;
  try{ r = await API.human_move(uci); }
  catch(e){ console.warn('[lens] move failed', e); r={error:'the move did not go through'}; }
  if(r.error){ busy=false; setStatus('⚠ '+r.error); sel=prev; renderBoard(); return; }
  cur=r; renderBoard(); renderMoves();
  busy=false;
  await advance();
}

/* promotion picker */
function askPromo(base, promos){
  pendingPromo=base;
  const box=$('promoglyphs'); box.innerHTML='';
  const order=['q','r','b','n'].filter(p=>promos.includes(base+p));
  const white=cur.turn==='white';
  for(const p of order){
    const b=document.createElement('button');
    b.appendChild(pieceImg(white?p.toUpperCase():p));
    b.onclick=async()=>{ $('promo').style.display='none'; const u=pendingPromo+p; pendingPromo=null; await doHuman(u); };
    box.appendChild(b);
  }
  $('promo').style.display='flex';
}

/* ---- panels ---- */
let lastPolArgs=null;         // last renderPolicy call, so overlays can repaint it
function renderPolicy(pol, wdl, actfile, playedUci, mlh, value){
  lastPolArgs=[pol,wdl,actfile,playedUci,mlh,value];
  const box=$('policy'); box.innerHTML='';
  const abl=ablPolicy();      // {uci: p_ablated} while the ablation toggle is live
  const sr=abl ? null : searchRows();   // {uci: search row} for a searched position
  $('wdl').classList.toggle('cmp', !!abl);
  // an action-value model (searchless) states a win probability per move, not a softmax policy
  const winProb = MODEL_INFO && MODEL_INFO.caps && MODEL_INFO.caps.policy === 'win_prob';
  const polWord = winProb ? 'Win probability' : 'Policy';
  $('poltitle').textContent = abl
    ? `${polWord} · clean (blue) vs ${ablData.label} ${ablData.word||'ablated'} (red)${steerSet.length && ablKey===steerKeyNow() ? ' · sorted by the steered policy' : ''}`
    : sr ? 'Raw policy (blue) · search visits (green)'
    : (pol ? `${polWord} · ${pol.length} legal moves` : `${polWord} over legal moves`);
  if(pol && pol.length){
    // ablating re-sorts the list by signed Δ — the moves the head was holding up
    // sink to the bottom, the ones it was suppressing rise to the top
    // a steer set shows the steered policy itself: sorted by the red bars, so what
    // the steered engine would play is at the top
    const steering = abl && steerSet.length && ablKey===steerKeyNow();
    const list = !abl ? pol
      : steering ? pol.slice().sort((a,b)=>(abl[b.uci]||0)-(abl[a.uci]||0))
      : pol.slice().sort((a,b)=>((abl[b.uci]||0)-b.p)-((abl[a.uci]||0)-a.p));
    list.forEach((m,i)=>{
      const row=document.createElement('div');
      row.className='prow'+(abl?' cmp':sr?' cmp'+(m.uci===lastSearch.bestmove?' top':''):(i===0?' top':''))
        +(playedUci&&m.uci===playedUci?' played':'');
      row.dataset.uci=m.uci;
      row.onclick=()=>openMoveLens(m.uci, m.san);
      if(abl){
        // same shape as the second-rating compare, but the overlay is the ablated pass
        const pb=abl[m.uci]||0, dlt=(pb-m.p)*100, cls=dlt>=0?'up':'down';
        row.title=`clean: ${(m.p*100).toFixed(1)}% · ${steering?'steered':'ablated'}: ${(pb*100).toFixed(1)}%`;
        row.innerHTML=`<span class="san">${m.san}</span>`+
          `<span class="dualbar"><span class="bar a" style="width:${Math.max(1,m.p*100).toFixed(1)}%"></span>`+
          `<span class="bar r" style="width:${Math.max(1,pb*100).toFixed(1)}%"></span></span>`+
          (steering ? `<span class="pct">${(pb*100).toFixed(1)}%</span>`
                    : `<span class="pct delta ${cls}">${dlt>=0?'+':''}${dlt.toFixed(1)}</span>`);
      } else if(sr){
        // the network's raw probability over the share of the search's visits
        const v=sr[m.uci]||{n:0,share:0,q:null};
        row.title=`raw policy ${(m.p*100).toFixed(1)}% · ${v.n} visits (${(v.share*100).toFixed(1)}%)`+
          (v.q==null?'':` · Q ${v.q>=0?'+':''}${v.q.toFixed(3)}`);
        row.innerHTML=`<span class="san">${m.san}</span>`+
          `<span class="dualbar"><span class="bar a" style="width:${Math.max(1,m.p*100).toFixed(1)}%"></span>`+
          `<span class="bar b" style="width:${Math.max(1,v.share*100).toFixed(1)}%"></span></span>`+
          `<span class="pct">${(v.share*100).toFixed(1)}%</span>`;
      } else {
        // bar width = the move's actual probability mass (0–100%), so the track reads as a true slider
        row.innerHTML=`<span class="san">${m.san}</span>`+
          `<span class="barwrap"><span class="bar" style="width:${Math.max(1.5,(m.p*100)).toFixed(1)}%"></span></span>`+
          `<span class="pct">${(m.p*100).toFixed(1)}%</span>`;
      }
      box.appendChild(row);
    });
    if(abl){ box.insertAdjacentHTML("beforeend",
      `<div class="snote" style="margin-top:5px">sorted by Δ = p(ablated) − p(clean)</div>`); }
  }
  if(wdl || value){
    if(abl){
      $('wdl').innerHTML = valueRowHtml('clean', wdl, value) + valueRowHtml('abl', ablData.wdl_abl, ablData.value_abl);
    } else if(wdl){
      const w=Math.round(wdl.win*100), d=Math.round(wdl.draw*100), l=Math.max(0,100-w-d);
      $('wdl').innerHTML=`<div class="w" style="width:${w}%">${w>8?w+'%':''}</div>`+
        `<div class="d" style="width:${d}%">${d>8?d+'%':''}</div>`+
        `<div class="l" style="width:${l}%">${l>8?l+'%':''}</div>`;
    } else {
      $('wdl').innerHTML = scoreHtml(value.expected, 8);
    }
  }
  // moves-left head (Leela): expected plies to the end of the game
  const mlhEl = $('mlh');
  if(mlhEl) mlhEl.textContent = (mlh === null || mlh === undefined) ? '' : `moves-left head: ~${Math.round(mlh)} plies to the end of the game`;
  $('actfile').textContent = actfile ? '↳ saved '+actfile.split('/').slice(-1)[0] : '';
  markLensedRows();
}
/* ---- search (Leela): visits and Q beside the raw policy, the PV ----
   One search is kept; its visits overlay the policy list while the board shows
   the searched position, and its PV moves open that line in every panel. */
let searchNodes=400, lastSearch=null, pvIndex=null, searching=false;
const NODE_CHOICES=[100, 400, 1600];
const PV_CHIPS=8;      // plies of the PV shown as chips; the rest is in the tooltip
function setupSearchUi(info){
  const card=$('searchcard'); if(!card) return;
  card.style.display = info.search ? '' : 'none';
  if(!info.search) return;
  const el=$('nodeChips'); el.innerHTML='';
  NODE_CHOICES.forEach(n=>{
    const c=document.createElement('div'); c.className='chip'+(n===searchNodes?' active':'');
    c.textContent=n; c.title=`${n} nodes`;
    c.onclick=()=>{ searchNodes=n; el.querySelectorAll('.chip').forEach(x=>x.classList.toggle('active', x===c)); };
    el.appendChild(c);
  });
}
function searchRows(){
  if(!lastSearch || !cur || lastSearch.root_fen!==cur.fen) return null;
  return Object.fromEntries(lastSearch.rows.map(r=>[r.uci, r]));
}
function renderSearch(){
  const note=$('searchnote'), stat=$('searchstat'), pv=$('pvrow');
  if(!note || $('searchcard').style.display==='none') return;
  pv.innerHTML='';
  $('pvbackrow').style.display = pvIndex===null ? 'none' : '';
  note.classList.remove('err');
  if(searching) return;
  const s=lastSearch;
  stat.textContent='';
  if(!s){ note.textContent="what Leela's search makes of this policy"; return; }
  if(pvIndex===null && s.root_fen!==cur.fen){ note.textContent='new position · search again'; return; }
  const row=u=>s.rows.find(r=>r.uci===u)||{san:u||'—'};
  stat.textContent = `${s.nodes} nodes · ${s.seconds.toFixed(1)} s`
    + (s.root.q==null ? '' : ` · Q ${s.root.q>=0?'+':''}${s.root.q.toFixed(3)}`);
  note.innerHTML = s.overruled
      ? `<b class="over">overruled</b> · plays <b>${row(s.bestmove).san}</b> over the raw <b>${row(s.raw_top).san}</b>`
      : `agrees with the raw policy · <b>${row(s.bestmove).san}</b>`;
  const line = s.pv_moves.map(m=>(m.num?m.num+' ':'')+m.san).join(' ');
  s.pv_moves.slice(0, PV_CHIPS).forEach((m,i)=>{
    const c=document.createElement('span');
    c.className='chip'+(pvIndex===i+1?' active':'');
    c.textContent=(m.num?m.num+' ':'')+m.san;
    c.title=`show the position after ${m.san} in every panel\nPV: ${line}`;
    c.onclick=()=>gotoPv(i+1);
    pv.appendChild(c);
  });
  if(s.pv_moves.length > PV_CHIPS){
    const more=document.createElement('span'); more.className='snote';
    more.textContent=`+${s.pv_moves.length-PV_CHIPS} plies`; more.title='PV: '+line;
    pv.appendChild(more);
  }
}
async function doSearch(){
  if(!API || busy || searching || !cur || cur.game_over) return;
  searching=true; $('searchbtn').disabled=true;
  const note=$('searchnote'); note.classList.remove('err');
  note.textContent=`searching ${searchNodes} nodes…`; $('pvrow').innerHTML=''; $('searchstat').textContent='';
  let r;
  try{ r = await API.search(searchNodes); }catch(e){ r={error:String(e)}; }
  searching=false; $('searchbtn').disabled=false;
  if(!r || r.error){ note.textContent='⚠ '+((r&&r.error)||'search failed'); note.classList.add('err'); return; }
  lastSearch=r.search;
  renderSearch();
  if(lastPolArgs) renderPolicy(...lastPolArgs);
}
async function gotoPv(k){
  if(!API || busy || searching) return;
  const r = await API.search_pv(k);
  if(!r || r.error){ setStatus('⚠ '+((r&&r.error)||'could not open the PV')); return; }
  cur=r; pvIndex=r.pv_index; lastSearch=r.search; setupMode=true; syncModeSelect();
  mpBrowse=null; renderStrip();
  sel=null; renderBoard(); renderMoves();
  await advance();
}
async function leavePv(){
  if(!API || busy) return;
  const r = await API.go_back();
  cur=r; pvIndex=null; mpBrowse=null; renderStrip(); setupMode=r.human_color==='both'; syncModeSelect();
  if(r.search) lastSearch=r.search;
  sel=null; renderBoard(); renderMoves();
  await advance();
}
$('searchbtn').onclick=()=>doSearch();
$('pvback').onclick=()=>leavePv();

/* ---- "Analyze many positions": the drawer's second tab ----
   A pool (the bundled ordinary positions, or this game) is scanned once on a
   background thread; every neuron's peak per position is kept, so the grid of
   each layer's strongest neurons and any neuron's strongest positions come
   from it. The grid is drawn as the causal-heads grid is, every board as the
   attention and neuron boards are. */
let mpTab=false, mpReport=null, mpSel=null, mpData=null, mpPoll=null, mpBrowse=null,
    mpSelTimer=null, mpShown=0, mpScanId=null;
function mpOn(on){
  mpTab=!!on;
  $('mltitle').classList.toggle('off', mpTab); $('mptitle').classList.toggle('off', !mpTab);
  $('mpctl').style.display = mpTab ? 'flex' : 'none';
  $('mlmove').style.display = mpTab ? 'none' : '';
  $('mlhint').style.display = mpTab ? 'none' : '';
  $('mlbody').style.display = mpTab ? 'none' : '';
  $('mpbody').style.display = mpTab ? 'flex' : 'none';
  if(mpTab){ renderMpGrid(); renderMpUnit(); }
}
function mpOpen(){ setDrawerOpen(true); mpOn(true); }
$('mptitle').addEventListener('click', e=>{ e.stopPropagation(); mpOpen(); });
$('mltitle').addEventListener('click', e=>{
  if(!mpTab) return;                       // the drawer's own click handling as before
  e.stopPropagation(); setDrawerOpen(true); mpOn(false);
});
$('mpwhere').onclick=()=>{ mpSel={layer:nLayer, neuron:nIdx}; mpOpen(); mpFetchUnit(); };

function mpBoard(el, size){                // an .attboard of 64 .attcell cells, no clicks
  el.innerHTML=''; el.style.width=size+'px'; el.style.maxWidth='none';
  for(let i=0;i<64;i++){
    const d=document.createElement('div'); d.className='attcell'; el.appendChild(d);
    const r=Math.floor(i/8), c=i%8;
    if(c===0){ const sp=document.createElement('span'); sp.className='attcoord r'; d.appendChild(sp); }
    if(r===7){ const sp=document.createElement('span'); sp.className='attcoord f'; d.appendChild(sp); }
  }
}
// paint a board: `act` (64, the model's frame) on the real squares of a position
// whose side to move is `turn` (pieces from `fen`), in the board's orientation;
// with turn null the map itself is drawn, the side to move at the bottom
function mpPaint(el, act, m, turn, fen, colf){
  const map = fen ? parseFen(fen) : null;
  [...el.children].forEach((cell, i)=>{
    const r=Math.floor(i/8), c=i%8;
    const name = turn ? sqName(r, c) : FILES[c]+(8-r);
    const canon = turn ? realToCanon(name, turn) : (7-r)*8+c;
    const light=(FILES.indexOf(name[0])+(+name[1]))%2===0;
    cell.className='attcell '+(light?'lt':'dk');
    cell.style.background = act ? colf(act[canon]/m) : (light ? 'var(--sq-light)' : 'var(--sq-dark)');
    const rc=cell.querySelector('.attcoord.r'); if(rc) rc.textContent=name[1];
    const fc=cell.querySelector('.attcoord.f'); if(fc) fc.textContent=name[0];
    const old=cell.querySelector('img.pc'); if(old) old.remove();
    if(map && map[name]) cell.appendChild(pieceImg(map[name]));
  });
}
function mpSizes(){                         // fit the drawer, as renderAblGrid does
  const dh=($('mlens')&&$('mlens').clientHeight)||300, vw=window.innerWidth||1400;
  return {h:Math.max(120, dh-104), w:vw};
}

/* ---- scanning ---- */
$('mpscan').onclick=()=>mpScan();
$('mpstop').onclick=async()=>{ await API.scan_stop(); mpTick(); };
$('mpgo').onclick=async()=>{ await API.scan_continue(); mpTick(); };
let mpFens=null, mpFile='';                 // the lines of the chosen file of FENs
$('mppool').onchange=()=>{ if($('mppool').value==='fens' && !mpFens) $('mpfile').click(); else $('mpstat').textContent='press Scan'; };
$('mpfile').onchange=()=>{
  const f=$('mpfile').files[0]; if(!f) return;
  f.text().then(t=>{ mpFens=t.split(/\r?\n/); mpFile=f.name;
    $('mpstat').textContent=`${mpFens.filter(l=>l.trim()&&!l.trim().startsWith('#')).length} FENs from ${f.name} · press Scan`; });
  $('mpfile').value='';
};
async function mpScan(){
  if(!API) return;
  const pool=$('mppool').value;
  if(pool==='fens' && !mpFens){ $('mpfile').click(); return; }
  const r=await API.scan_start(pool, elo, pool==='fens' ? mpFens : null);
  if(r.error){ $('mpstat').textContent='⚠ '+r.error; return; }
  if(r.id!==mpScanId){ mpScanId=r.id; mpReport=null; mpData=null; mpShown=0; renderMpGrid(); renderMpUnit(); }
  mpTick();
}
async function mpTick(){
  clearTimeout(mpPoll);
  const st=await API.scan_status();
  const stat=$('mpstat'), live=st.state==='running'||st.state==='paused';
  $('mpstop').style.display = live ? '' : 'none';
  $('mpgo').style.display = st.state==='paused' ? '' : 'none';
  if(st.state==='none'){ stat.textContent='scan a pool to rank its neurons'; return; }
  const pct=st.total ? Math.round(100*st.done/st.total) : 0;
  const rating = st.elo==null ? '' : ` · elo ${st.elo}`;
  if(st.state==='running') stat.innerHTML=`<span class="mpbar"><i style="width:${pct}%"></i></span>${st.done.toLocaleString()} / ${st.total.toLocaleString()} · ${st.seconds.toFixed(1)} s`+(st.eta!=null?` · ~${Math.ceil(st.eta)} s left`:'');
  else if(st.state==='paused') stat.textContent=`⏸ ${st.done} of ${st.total.toLocaleString()} scanned · about ${Math.ceil(st.eta)} s more at this speed`;
  else if(st.state==='error') stat.textContent='⚠ '+st.error;
  else {
    const stale = st.elo!=null && st.elo!==elo ? ` · scanned at elo ${st.elo}, now ${elo}: Scan again` : '';
    stat.textContent=`${st.state==='stopped'?'stopped after':'scanned'} ${st.done.toLocaleString()} of ${st.label} in ${st.seconds.toFixed(1)} s${rating} · raw mean peak${stale}`;
  }
  // the grid fills in as the scan goes (every ~10%), and is final when it ends
  if(st.done && (!live || st.done-mpShown >= Math.max(1, st.total/10))){
    mpShown=st.done; await mpFetchReport();
  }
  if(live) mpPoll=setTimeout(mpTick, 300);
}
async function mpFetchReport(){
  const r=await API.scan_report(10);
  if(!r || r.error) return;
  mpReport=r;
  if(!mpSel){                              // nothing picked yet: the strongest neuron
    let best=null;
    r.grid.forEach((row,j)=>row.forEach(c=>{ if(!best || c.mean>best.mean) best={layer:r.layers[j], neuron:c.neuron, mean:c.mean}; }));
    if(best){ mpPick(best.layer, best.neuron); return; }
  }
  renderMpGrid(); mpFetchUnit();
}

/* ---- the grid: each layer's strongest neurons, as the causal-heads grid ---- */
function renderMpGrid(){
  const el=$('mpgrid'); if(!el) return;
  el.innerHTML='';
  const r=mpReport;
  if(!r){ $('mpgridlabel').textContent='top neurons · mean peak activation'; $('mpgridlegend').style.display='none'; return; }
  const nb=r.grid.length, k=Math.max(...r.grid.map(row=>row.length));
  const cs=gridCell(k, nb);                 // the causal-heads grid's own sizing
  el.style.gridTemplateColumns='16px repeat('+k+','+cs+'px)';
  el.style.gridTemplateRows='14px repeat('+nb+','+cs+'px)';
  el.style.width=(16+k*cs+k)+'px';
  $('mpgridbox').style.width=Math.max(300, 16+k*cs+k)+'px';
  $('mpgridlabel').textContent=`top neurons · mean peak over ${r.n.toLocaleString()} positions`;
  let m=1e-9; r.grid.forEach(row=>row.forEach(c=>{ m=Math.max(m, c.mean); }));
  $('mpgridlegend').style.display=''; $('mpgridmax').textContent=m.toFixed(1);
  el.appendChild(Object.assign(document.createElement('div'),{className:'agc agl'}));
  for(let i=0;i<k;i++){ const d=document.createElement('div'); d.className='agc agl'; d.textContent=(cs>=16||i%4===0)?'#'+(i+1):''; el.appendChild(d); }
  r.grid.forEach((row,j)=>{
    const L=r.layers[j];
    const lb=document.createElement('div'); lb.className='agc agl'; lb.textContent='L'+L; el.appendChild(lb);
    for(let i=0;i<k;i++){
      const c=row[i], d=document.createElement('div'); d.className='agc cell';
      if(c){
        d.style.background=viridis(c.mean/m);
        d.title=`L${L}·n${c.neuron} · mean peak ${c.mean.toFixed(2)} · #${i+1} in L${L}`;
        if(mpSel && mpSel.layer===L && mpSel.neuron===c.neuron) d.classList.add('strong');
        d.onclick=()=>mpPick(L, c.neuron);
      }
      el.appendChild(d);
    }
  });
  $('mpnote').textContent=mpSel ? `selected L${mpSel.layer}·n${mpSel.neuron}` : '';
}
function mpPick(L, n){
  mpSel={layer:L, neuron:n}; renderMpGrid();   // the tab and the Neurons card: one neuron
  nLayer=L; nIdx=n; $('nlayer').value=L; $('nidx').value=n;
  mpData=null; renderMpUnit(); mpFetchUnit();
  updateNeuron();
}
function mpOnNeuron(){                       // the neuron card changed its neuron
  if(!mpTab || !mpReport) return;
  if(mpSel && mpSel.layer===nLayer && mpSel.neuron===nIdx && mpData && mpData.layer===nLayer && mpData.neuron===nIdx) return;
  mpSel={layer:nLayer, neuron:nIdx}; renderMpGrid();
  clearTimeout(mpSelTimer); mpSelTimer=setTimeout(mpFetchUnit, 200);
}
async function mpFetchUnit(){
  if(!mpSel){ renderMpUnit(); return; }
  if(!mpReport){ mpData=null; renderMpUnit(); return; }
  const want=mpSel, scan=mpScanId;
  const d = await API.neuron_positions(want.layer, want.neuron, 8);
  if(scan!==mpScanId || !mpSel || mpSel.layer!==want.layer || mpSel.neuron!==want.neuron) return;   // superseded
  mpData = (d && !d.error) ? d : null;
  renderMpUnit();
}

/* ---- one neuron: where it fires on average, and its strongest positions ---- */
function renderMpUnit(){
  const {h, w}=mpSizes();
  const avg=$('mpavg'), grid=$('mptilegrid'), legend=$('mpavglegend');
  const name = mpSel ? `L${mpSel.layer}·n${mpSel.neuron}` : '';
  $('mpunitlabel').textContent = name ? `${name} · mean activation per square` : 'mean activation per square';
  if(!mpData){
    const msg = !mpReport ? (mpSel ? `scan a pool to see where ${name} fires` : 'scan a pool, then click a neuron') : 'loading…';
    avg.innerHTML=''; avg.style.display='none'; legend.style.display='none';
    $('mpstats').textContent=''; grid.innerHTML=`<div class="mpempty">${msg}</div>`;
    return;
  }
  const d=mpData, bs=Math.max(120, Math.min(260, h-70));
  $('mpunit').style.width=bs+'px';
  avg.style.display=''; legend.style.display=''; mpBoard(avg, bs);
  const am=Math.max(...d.squares.map(Math.abs))||1e-9;
  mpPaint(avg, d.squares, am, null, null, divmap);
  $('mpstats').textContent=`mean ${d.mean.toFixed(1)} · sd ${d.std.toFixed(1)} · max ${d.max.toFixed(1)} · #${d.rank} in L${d.layer}`;
  $('mpstats').title=`over ${d.n.toLocaleString()} positions; the board is the model's frame, the side to move at the bottom`;
  // the gallery: 2 rows of 4 plain boards, as large as the drawer allows
  const right=document.querySelector('.mptiles').clientWidth||600;
  const ts=Math.max(80, Math.floor(Math.min((h-30)/2, (right-3*10)/4)));
  grid.style.gridTemplateColumns=`repeat(4, ${ts}px)`;
  grid.innerHTML='';
  d.tiles.forEach((t,i)=>{
    const tile=document.createElement('div'); tile.className='mptile';
    const side = ts>=120 ? (t.turn==='white'?'White':'Black') : (t.turn==='white'?'W':'B');
    tile.insertAdjacentHTML('beforeend', `<div class="attlabel">${side} · ${t.peak.toFixed(1)}${ts>=120?' on':''} ${t.square}</div>`);
    const b=document.createElement('div'); b.className='attboard'; mpBoard(b, ts);
    mpPaint(b, null, 1, t.turn, t.fen, null);
    tile.appendChild(b);
    tile.title=`#${t.index} in ${d.label} · click to open it in every panel`;
    tile.onclick=()=>mpOpenTile(i);
    grid.appendChild(tile);
  });
}

/* ---- opening a position: every panel shows it; the strip steps through them ---- */
async function mpOpenTile(i, data=mpData){
  if(!API || busy || !data) return;
  const t=data.tiles[i]; if(!t) return;
  const r=await API.open_position(t.index, data.scan_id);
  if(!r || r.error){ setStatus('⚠ '+((r&&r.error)||'could not open the position')); return; }
  cur=r; mpBrowse={k:i, data}; pvIndex=null; setupMode=true; syncModeSelect();
  mpSel={layer:data.layer, neuron:data.neuron};        // the Neurons card shows that neuron
  nLayer=data.layer; nIdx=data.neuron; $('nlayer').value=data.layer; $('nidx').value=data.neuron;
  setDrawerOpen(false);                    // every panel in view; the strip steps on
  sel=null; renderBoard(); renderMoves(); renderStrip();
  await advance();
}
async function mpBack(){
  if(!API || busy) return;
  const r=await API.go_back();
  cur=r; pvIndex=null; mpBrowse=null; renderStrip(); setupMode=r.human_color==='both'; syncModeSelect();
  sel=null; renderBoard(); renderMoves();
  await advance();
}
$('mpback').onclick=()=>mpBack();
$('mpprev').onclick=()=>{ if(mpBrowse && mpBrowse.k>0) mpOpenTile(mpBrowse.k-1, mpBrowse.data); };
$('mpnext').onclick=()=>{ if(mpBrowse && mpBrowse.k<mpBrowse.data.tiles.length-1) mpOpenTile(mpBrowse.k+1, mpBrowse.data); };
function renderStrip(){                       // the opened positions, under the board
  const st=$('mpstrip'); if(!st) return;
  $('movescard').style.display = mpBrowse ? 'none' : '';
  if(!mpBrowse){ st.style.display='none'; return; }
  const d=mpBrowse.data, t=d.tiles[mpBrowse.k];
  st.style.display='block';
  $('mpstriptext').innerHTML=`<b>L${d.layer}·n${d.neuron}</b> · ${mpBrowse.k+1} of ${d.tiles.length} · <b>${t.peak.toFixed(1)}</b> on ${t.square}`;
  const box=$('mpthumbs'); box.innerHTML='';
  const size=Math.max(36, Math.floor(($('boardwrap').clientWidth - 28 - 7*6)/8));
  const tm=Math.max(...d.tiles.flatMap(x=>x.act))||1e-9;
  d.tiles.forEach((x,i)=>{                    // heat only: pieces are unreadable this small
    const wrap=document.createElement('div'); if(i===mpBrowse.k) wrap.className='on';
    const b=document.createElement('div'); b.className='attboard'; mpBoard(b, size);
    mpPaint(b, x.act, tm, x.turn, null, v=>viridis(Math.max(0, v)));
    b.querySelectorAll('.attcoord').forEach(c=>c.remove());
    wrap.title=`${x.peak.toFixed(1)} on ${x.square}`;
    wrap.appendChild(b); wrap.onclick=()=>mpOpenTile(i, d);
    box.appendChild(wrap);
  });
}

function renderMoves(){
  // numbered from where the history starts: move 1 for a game, the FEN's move
  // number (and "16…" for Black) for a loaded or opened position
  const h=cur && cur.san_history ? cur.san_history : [];
  let n=(cur && cur.root_fullmove)||1, white=!(cur && cur.root_turn==='black'), out='';
  h.forEach((san,i)=>{
    if(white) out+=`${n}. ${san} `;
    else { out+=(i===0?`${n}… `:'')+`${san}  `; n++; }
    white=!white;
  });
  $('moves').textContent = out.trim() || '—';
  const fb=$('fenin'); if(fb && cur && document.activeElement!==fb) fb.value = cur.fen;
}
function setStatus(msg){
  if(msg){ $('status').innerHTML=msg; return; }
  if(cur && cur.game_over){ $('status').innerHTML=`<b>Game over</b> · ${cur.result} (${cur.termination||''})`; return; }
  $('status').textContent='';
}
function finishUI(){ sel=null; renderBoard(); setStatus(); }

/* ---- live attention panel (real QKᵀ / GAB / softmax for the current board) ---- */
let attLayer=0, attHead=0, attQueryReal='d4', lastAtt=null;
const ATT_IDS=['att_qk','att_gab','att_sum','att_neuron'];

function viridis(t){
  t=Math.max(0,Math.min(1,t));
  const s=[[68,1,84],[59,82,139],[33,144,141],[93,200,99],[253,231,37]];
  const x=t*(s.length-1), i=Math.min(Math.floor(x),s.length-2), f=x-i, a=s[i], b=s[i+1];
  const c=k=>Math.round(a[k]+(b[k]-a[k])*f);
  return `rgb(${c(0)},${c(1)},${c(2)})`;
}
// --- attention colormaps ---
function lerp3(a,b,t){return `rgb(${Math.round(a[0]+(b[0]-a[0])*t)},${Math.round(a[1]+(b[1]-a[1])*t)},${Math.round(a[2]+(b[2]-a[2])*t)})`;}
function divmap(v){ const mid=light?[255,255,255]:[24,28,36], blue=[64,132,234], orange=[244,134,58]; return lerp3(mid, v<0?blue:orange, Math.min(1,Math.abs(v))); }

function fillAttCells(el){          // 64 heat cells; click = set query
  for(let idx=0;idx<64;idx++){
    const r=Math.floor(idx/8), c=idx%8, name=sqName(r,c);
    const d=document.createElement('div');
    d.className='attcell '+((FILES.indexOf(name[0])+(+name[1]))%2===0?'lt':'dk');
    d.dataset.idx=idx;
    d.onclick=()=>{ attQueryReal=sqName(Math.floor(idx/8), idx%8); renderAttention(); renderBoard(); };
    if(c===0){ const sp=document.createElement('span'); sp.className='attcoord r'; sp.textContent=name[1]; d.appendChild(sp); }
    if(r===7){ const sp=document.createElement('span'); sp.className='attcoord f'; sp.textContent=name[0]; d.appendChild(sp); }
    el.appendChild(d);
  }
}
function buildAttBoards(){
  if(!IS_BOARD) return;                  // no board panels: the notices stand in
  ATT_IDS.forEach(id=>{
    const el=$(id); if(!el || el.children.length) return;
    fillAttCells(el);
  });
}
function relabelAttCoords(){
  if(!IS_BOARD) return;
  ATT_IDS.forEach(id=>{
    const el=$(id); if(!el) return;
    for(const cell of el.children){
      const idx=+cell.dataset.idx, name=sqName(Math.floor(idx/8), idx%8);
      const rc=cell.querySelector('.attcoord.r'); if(rc) rc.textContent=name[1];
      const fc=cell.querySelector('.attcoord.f'); if(fc) fc.textContent=name[0];
    }
  });
}
function paintRow(id, row, colf, markQuery=true){
  const el=$(id); if(!el || !row || !cur) return;
  for(const cell of el.children){
    const idx=+cell.dataset.idx, name=sqName(Math.floor(idx/8), idx%8);
    cell.style.background = colf(row[realToCanon(name, cur.turn)]);
    cell.classList.toggle('q', markQuery && name===attQueryReal);
  }
}
function termLabel(n){ return n==='content' ? 'QKᵀ' : (n==='gab' ? 'GAB' : n); }
function renderAttention(){
  if(!lastAtt || !cur || !IS_BOARD) return;
  const q = realToCanon(attQueryReal, cur.turn);
  const qk = lastAtt.qk[q], attn = lastAtt.attn && lastAtt.attn[q];
  if(!qk) return;
  // the second panel: the generated bias on smolgen models, else the first other term
  const extraName = lastAtt.gab ? 'gab' : Object.keys(lastAtt.terms||{})[0];
  const extra = !extraName ? null : (extraName==='gab' ? lastAtt.gab[q] : lastAtt.terms[extraName][q]);
  // The score terms are pre-softmax logits: diverging scale centered on 0,
  // symmetric per board (blue = negative, orange = positive).
  const dv = row => { let m=0; for(const v of row){ const a=Math.abs(v); if(a>m)m=a; } m=m||1; return v=>divmap(v/m); };
  paintRow('att_qk', qk, dv(qk));
  $('att_gab_box').style.display = extra ? '' : 'none';
  if(extra){
    $('att_gab_lbl').textContent = extraName==='gab' ? 'geometric attention (GAB) ' : extraName+' ';
    paintRow('att_gab', extra, dv(extra));
  }
  $('att_sum_lbl').textContent = 'final head attention matrix (scaled softmax('+
    (lastAtt.term_names||['content','gab']).map(termLabel).join(' + ')+')) ';
  // Last board = the head's ACTUAL attention: the softmax of the terms straight from
  // the engine. It's a probability distribution (this query's row sums to 1), so use a
  // sequential viridis scale from 0 to the row's peak weight, not the logit scale.
  if(attn){
    let am=0; for(const v of attn){ if(v>am)am=v; } am=am||1;
    paintRow('att_sum', attn, v=>viridis(v/am));
  } else {
    const sum = qk.map((v,i)=>v+(extra?extra[i]:0));   // fallback: pre-softmax logits
    paintRow('att_sum', sum, dv(sum));
  }
}
function canonToReal(idx, turn){
  const file=idx%8; let rank0=Math.floor(idx/8);
  if(turn==='black') rank0=7-rank0;   // undo the side-to-move board mirror
  return FILES[file]+(rank0+1);
}

function attKeyNow(){ return cur ? `${cur.fen}|${elo}|${attLayer}|${attHead}` : null; }
async function updateAttention(){
  if(!API || !cur || cur.game_over || simple) return;
  ensureAttUi(MODEL_INFO);
  updateAblation();          // keeps the red policy overlay in step with the picked head
  updateNeuron();            // and the neuron panel (its activation + overlay) with the board
  updateSteer();             // and the steer set's overlay
  if(!IS_BOARD) return;      // nothing to draw on: the notice stands in (ablation above still runs)
  const want=attKeyNow();
  try{
    const d = await API.attention(elo, attLayer, attHead);
    if(want!==attKeyNow()) return;       // superseded
    if(d && !d.error){
      if(d.num_heads && $('headChips') && $('headChips').children.length !== d.num_heads){
        attHead = Math.min(attHead, d.num_heads - 1);
        buildChips('headChips', d.num_heads, attHead, i=>{ attHead=i; updateAttention(); });
      }
      lastAtt=d; renderAttention();
    }
  }catch(e){ console.warn('[lens] attention update failed', e); }
}

/* ---- exact single-head ablation (engine.ablate_head) ----
   A toggle, not a readout: while it is on, the ablated pass is drawn over the
   policy chart in red, exactly the way the second rating is drawn in green.
   The result is cached against fen|elo|layer|head and refetched whenever any of
   those change (board move, elo slider, another head picked). ---- */
let ablOn=false, ablData=null, ablKey=null, ablBusy=false, ablDirty=false, ablScale=0, nablScale=0;
const xs=s=>'×'+(+s).toFixed(2).replace(/\.?0+$/,'');   // ×0, ×0.5, ×2
function ablKeyNow(){ return cur ? `${cur.fen}|${elo}|${attLayer}|${attHead}|${ablScale}` : null; }
// the overlay the policy chart should draw right now, or null (off / stale / failed).
// One overlay at a time: the head toggle or the neuron toggle, whichever is on.
function ablPolicy(){
  if(!ablData) return null;
  if(steerSet.length && ablKey===steerKeyNow()) return ablData.p;
  if(ablOn && ablKey===ablKeyNow()) return ablData.p;
  if(nablOn && ablKey===neuronKeyNow()) return ablData.p;
  return null;
}

/* ---- the steer set: several heads and neurons steered at once (engine.steer),
   picked from the carrier grid and the causal-neurons list; the engine plays
   with it while it is on, so a circuit can be turned down and watched. */
let steerSet=[], steerScale=0, steerPick=false, steerBusy=false, steerDirty=false;
const steerName=c=>`L${c.layer}·${c.kind==='head'?'h':'n'}${c.index}`;
function steerKeyNow(){ return cur ? `${cur.fen}|${elo}|steer|${steerSet.map(steerName).join(',')}|${steerScale}` : null; }
function steerHas(kind, layer, index){ return steerSet.some(c=>c.kind===kind&&c.layer===layer&&c.index===index); }
function steerToggle(kind, layer, index){
  const i=steerSet.findIndex(c=>c.kind===kind&&c.layer===layer&&c.index===index);
  if(i>=0) steerSet.splice(i,1); else steerSet.push({kind, layer, index});
  if(steerSet.length && (ablOn||nablOn)){ ablOn=false; nablOn=false; updateAblation(); updateNeuronAblation(); }
  renderSteerBar(); updateSteer();
}
function renderSteerBar(){
  const bar=$('steerbar'); bar.classList.toggle('on', steerSet.length>0);
  const chips=$('steerchips'); chips.innerHTML='';
  if(steerSet.length>3){
    const ch=document.createElement('span'); ch.className='chip';
    const heads=steerSet.filter(c=>c.kind==='head').length, neurons=steerSet.length-heads;
    const parts=[];
    if(heads) parts.push(heads+(heads>1?' heads':' head'));
    if(neurons) parts.push(neurons+(neurons>1?' neurons':' neuron'));
    ch.textContent=parts.join(' and ');
    ch.dataset.tip=steerSet.map(steerName).join(', ');
    chips.appendChild(ch);
  }
  else for(const c of steerSet){
    const ch=document.createElement('span'); ch.className='chip';
    ch.innerHTML=`${steerName(c)}<b>✕</b>`; ch.title='remove from the set';
    ch.onclick=()=>steerToggle(c.kind, c.layer, c.index);
    chips.appendChild(ch);
  }
  $('steerx').textContent=xs(steerScale);
  document.querySelectorAll('#ablgrid .cell').forEach(d=>{ if(d.dataset.l!==undefined) d.classList.toggle('picked', steerHas('head', +d.dataset.l, +d.dataset.h)); });
  document.querySelectorAll('#nrows .nrow').forEach(r=>{ if(r.dataset.l!==undefined) r.classList.toggle('picked', steerHas('neuron', +r.dataset.l, +r.dataset.n)); });
}
async function updateSteer(){
  if(!steerSet.length){ if(ablData && ablKey && ablKey.includes('|steer|')){ ablData=null; ablKey=null; } repaintPolicy(); return; }
  if(!API || !cur || cur.game_over) return;
  const key=steerKeyNow();
  if(ablData && ablKey===key) return;
  if(steerBusy){ steerDirty=true; return; }
  steerBusy=true;
  try{
    const d=await API.steer(elo, steerSet, steerScale);
    if(!d || d.error){ ablData=null; ablKey=null; $('steernote').textContent='⚠ '+(d&&d.error?d.error:'steering failed'); }
    else {
      const p={}; for(const r of d.rows) p[r.uci]=r.p_abl;
      ablData={label:`${d.n} steered`, word:xs(d.scale), p:p, wdl_abl:d.wdl_abl, value_abl:d.value_abl}; ablKey=key;
      const top=d.rows.slice().sort((a,b)=>b.p_abl-a.p_abl)[0];
      $('steernote').textContent = top ? `top move ${top.san}` : '';
    }
    repaintPolicy();
  }catch(e){ console.error(e); ablData=null; ablKey=null; $('steernote').textContent='⚠ steering failed — see console'; repaintPolicy(); }
  finally{ steerBusy=false; if(steerDirty){ steerDirty=false; updateSteer(); } }
}
$('steerscale').oninput=e=>{ steerScale=+e.target.value; $('steerx').textContent=xs(steerScale); updateSteer(); };
$('steerclear').onclick=()=>{ steerSet=[]; renderSteerBar(); updateSteer(); };
$('steerpick').onclick=()=>{ steerPick=!steerPick; $('steerpick').classList.toggle('on', steerPick);
  $('steerpick').textContent=steerPick?'✓ Picking for steering':'Pick for steering'; };
function ablNote(msg, err){ const n=$('ablnote'); if(!n) return; n.textContent=msg; n.classList.toggle('err', !!err); }
function repaintPolicy(){
  if(cmpOn){ if(lastCmp) renderCompare(lastCmp); }
  else if(lastPolArgs) renderPolicy.apply(null, lastPolArgs);
}
async function updateAblation(){
  const btn=$('ablbtn'); if(!btn) return;
  btn.classList.toggle('on', ablOn); $('ablrow').classList.toggle('on', ablOn);
  btn.textContent = ablOn ? (ablScale===0 ? '✓ Ablating this head' : '✓ Steering this head') : 'Ablate / steer this head';
  if(!ablOn){ if(!steerSet.length){ ablData=null; ablKey=null; } ablNote(''); repaintPolicy(); return; }
  if(!API || !cur || cur.game_over) return;
  const key=ablKeyNow();
  if(ablData && ablKey===key) return;            // cached for this board/elo/head
  if(ablBusy){ ablDirty=true; return; }          // a stale request is in flight
  ablBusy=true; ablNote(`${ablScale===0?'ablating':'steering'} L${attLayer}·h${attHead}…`);
  try{
    const d=await API.ablate(elo, attLayer, attHead, ablScale);
    if(!ablOn) return;          // switched off, or over to the neuron, meanwhile: the overlay is not this one's
    if(!d || d.error){
      ablData=null; ablKey=null;
      ablNote('⚠ '+(d && d.error ? d.error : 'ablation failed'), true);
    } else {
      const p={}; for(const r of d.rows) p[r.uci]=r.p_abl;
      ablData={label:`L${d.layer}·h${d.head}`, word:d.scale?xs(d.scale):'ablated', p:p, wdl_abl:d.wdl_abl, value_abl:d.value_abl}; ablKey=key;
      ablNote(d.scale ? `L${d.layer}·h${d.head} write ${xs(d.scale)} · red = steered` : `L${d.layer}·h${d.head} write removed · red = ablated`);
    }
    repaintPolicy();
  }catch(e){
    console.warn('[lens] ablation failed', e);
    if(!ablOn) return;
    ablData=null; ablKey=null; ablNote('⚠ ablation failed — see console', true); repaintPolicy();
  }finally{
    ablBusy=false;
    if(ablDirty){ ablDirty=false; updateAblation(); }
  }
}
$('ablbtn').onclick=()=>{ ablOn=!ablOn; if(ablOn && nablOn){ nablOn=false; updateNeuronAblation(); }
  if(ablOn && steerSet.length){ steerSet=[]; renderSteerBar(); } updateAblation(); };
$('ablscale').oninput=()=>{ $('ablx').textContent=xs($('ablscale').value); };
$('ablscale').onchange=()=>{ ablScale=+$('ablscale').value; updateAblation(); };

/* ---- neuron panel: one MLP unit's activation per square + exact ablation ----
   Mirrors the head panel: pick a unit (inputs, ◀ ▶, or a click in the
   microscope's carrier-neuron table), see what it fires on, toggle its exact
   removal as the red overlay on the policy chart. ---- */
let nLayer=0, nIdx=0, lastNeu=null, nablOn=false, nablBusy=false, nablDirty=false;
let neurOv=null, neurOvKey=null;   // per-layer most-active units, cached per position
function neuronKeyNow(){ return cur ? `${cur.fen}|${elo}|n|${nLayer}|${nIdx}|${nablScale}` : null; }
function nablNote(msg, err){ const n=$('nablnote'); if(!n) return; n.textContent=msg; n.classList.toggle('err', !!err); }
function clampNeuron(){
  const i=MODEL_INFO||{}; const nb=i.num_blocks||8, nn=i.mlp_dim||(lastNeu&&lastNeu.n_neurons)||512;
  nLayer=((Math.round(+nLayer)||0)%nb+nb)%nb; nIdx=((Math.round(+nIdx)||0)%nn+nn)%nn;
  $('nlayer').value=nLayer; $('nidx').value=nIdx;
}
function renderNeuron(){
  if(!lastNeu || !cur || !IS_BOARD) return;
  const a=lastNeu.act; let m=1e-9; for(const v of a){ const x=Math.abs(v); if(x>m)m=x; }
  paintRow('att_neuron', a, v=>divmap(v/m), false);
  $('nlabel').textContent=`L${lastNeu.layer}·n${lastNeu.neuron} · activation per square`;
  renderNet();
}
async function updateNeuron(){
  if(!API || !cur || cur.game_over) return;
  clampNeuron();
  const okey=`${cur.fen}|${elo}`;
  if(neurOvKey!==okey){
    try{ const o=await API.neurons_overview(elo); if(o && !o.error){ neurOv=o; neurOvKey=okey; } }
    catch(e){ console.warn('[lens] neurons_overview failed', e); }
  }
  renderNet();
  if(IS_BOARD){                         // its activation per square: a board to paint
    try{
      const d=await API.neuron(elo, nLayer, nIdx);
      if(d && !d.error){ lastNeu=d; renderNeuron(); }
    }catch(e){ console.warn('[lens] neuron update failed', e); }
  }
  updateNeuronAblation();
  mpOnNeuron();
}
async function updateNeuronAblation(){
  const btn=$('nablbtn'); if(!btn) return;
  btn.classList.toggle('on', nablOn); $('nablrow').classList.toggle('on', nablOn);
  btn.textContent = nablOn ? (nablScale===0 ? '✓ Ablating this neuron' : '✓ Steering this neuron') : 'Ablate / steer this neuron';
  if(!nablOn){ if(!ablOn && !steerSet.length){ ablData=null; ablKey=null; } nablNote(''); repaintPolicy(); return; }
  if(!API || !cur || cur.game_over) return;
  const key=neuronKeyNow();
  if(ablData && ablKey===key) return;
  if(nablBusy){ nablDirty=true; return; }
  nablBusy=true; nablNote(`${nablScale===0?'ablating':'steering'} L${nLayer}·n${nIdx}…`);
  try{
    const d=await API.ablate_neuron(elo, nLayer, nIdx, nablScale);
    if(!nablOn) return;         // switched off, or over to the head, meanwhile
    if(!d || d.error){ ablData=null; ablKey=null; nablNote('⚠ '+(d && d.error ? d.error : 'ablation failed'), true); }
    else {
      const p={}; for(const r of d.rows) p[r.uci]=r.p_abl;
      ablData={label:`L${d.layer}·n${d.neuron}`, word:d.scale?xs(d.scale):'ablated', p:p, wdl_abl:d.wdl_abl, value_abl:d.value_abl}; ablKey=key;
      nablNote(d.scale ? `L${d.layer}·n${d.neuron} write ${xs(d.scale)} · red = steered` : `L${d.layer}·n${d.neuron} write removed · red = ablated`);
    }
    repaintPolicy();
  }catch(e){
    console.warn('[lens] neuron ablation failed', e);
    if(!nablOn) return;
    ablData=null; ablKey=null; nablNote('⚠ ablation failed — see console', true); repaintPolicy();
  }finally{
    nablBusy=false;
    if(nablDirty){ nablDirty=false; updateNeuronAblation(); }
  }
}
$('nablbtn').onclick=()=>{ nablOn=!nablOn; if(nablOn && ablOn){ ablOn=false; updateAblation(); }
  if(nablOn && steerSet.length){ steerSet=[]; renderSteerBar(); } updateNeuronAblation(); };
$('nablscale').oninput=()=>{ $('nablx').textContent=xs($('nablscale').value); };
$('nablscale').onchange=()=>{ nablScale=+$('nablscale').value; updateNeuronAblation(); };
$('nlayer').onchange=()=>{ nLayer=+$('nlayer').value; updateNeuron(); };
$('nidx').onchange=()=>{ nIdx=+$('nidx').value; updateNeuron(); };
$('nprev').onclick=()=>{ nIdx-=1; updateNeuron(); };
$('lprev').onclick=()=>{ nLayer-=1; updateNeuron(); };
$('lnext').onclick=()=>{ nLayer+=1; updateNeuron(); };
$('nnext').onclick=()=>{ nIdx+=1; updateNeuron(); };
function buildChips(id, n, current, onpick){
  const el=$(id); if(!el) return;
  const count = Math.max(0, Number(n) || 0);
  if(!count) return;
  // Bare indices — the row's own "Layer"/"Head" label says which is which. The
  // L3·h5 form is still the app-wide name everywhere a head is named on its own
  // (carrier grid, ablation status). (aN/mN name depth points, not heads.)
  el.innerHTML='';
  for(let i=0;i<count;i++){
    const b=document.createElement('div');
    b.className='chip'+(i===current?' active':''); b.textContent=i; b.dataset.i=i;
    b.onclick=()=>{ el.querySelectorAll('.chip').forEach(c=>c.classList.toggle('active',+c.dataset.i===i)); onpick(i); };
    el.appendChild(b);
  }
}
function ensureAttUi(info){    // idempotent: builds the boards + chips once
  if(!info) return;
  buildAttBoards();
  const lc=$('layerChips'), hc=$('headChips');
  if(lc && !lc.children.length) buildChips('layerChips', info.num_blocks||8, attLayer, i=>{ attLayer=i; updateAttention(); });
  if(hc && !hc.children.length) buildChips('headChips', info.num_heads||8, attHead, i=>{ attHead=i; updateAttention(); });
}

/* ---- the one drawer, and the layout around the board ----
   The microscope is always docked at the bottom as a peek; "open" pulls it up to
   the bottom edge of the board and no further (collapsing keeps its state). The
   right-hand columns are cut to the board's height too, so the policy list ends
   where the board ends and everything below that line belongs to the drawer. */
function fitLayout(){
  const bw=$('boardwrap'), dr=$('mlens'); if(!bw || !dr) return;
  // layout geometry (offset*, unaffected by the open-state scale transform)
  // with the drawer up .wrap is the offset parent, so its own top (the header) is added back
  let head=0;
  if(bw.offsetParent!==document.body) head=bw.offsetParent.offsetTop;
  const boardBottom=head+bw.offsetTop+bw.offsetHeight, colBottom=boardBottom+(simple?0:EXTRA);
  let wrapTop=16;
  document.querySelectorAll('.right, .arch, .neur').forEach(col=>{
    wrapTop=head+col.offsetTop;
    col.style.height=Math.max(220, colBottom-wrapTop)+'px';
  });
  // open, the drawer's top edge sits RAISE above the board's bottom edge; the top
  // layout scales so the columns' bottom edge (and the board's) ends above it
  const dock=parseInt(getComputedStyle(document.documentElement).getPropertyValue('--dock'))||112;
  const drawerTop=boardBottom-RAISE;
  dr.style.height=Math.max(dock+40, window.innerHeight-drawerTop-10)+'px';
  const shrink=Math.min(1, (drawerTop-8-wrapTop)/Math.max(1, colBottom-wrapTop));
  document.documentElement.style.setProperty('--shrink', shrink.toFixed(4));
}
function setDrawerOpen(on){
  $('mlens').classList.toggle('open', !!on);
  document.body.classList.toggle('microscope', !!on);
}
function collapseDrawers(){ setDrawerOpen(false); }
/* clicking the peeking drawer pulls it up; when it's already open, clicks fall
   through to its controls */
$('mlens').addEventListener('click', e=>{
  if($('mlens').classList.contains('open')) return;
  if(e.target.closest('button')) return;
  openMicroscope();
});

/* ---- skill comparison: policy at two ratings, same position ---- */
$('cmpchk').onchange=e=>{
  cmpOn=e.target.checked;
  $('cmpbox').classList.toggle('hidden', !cmpOn);
  scheduleProbe();
};
$('cmpelo').addEventListener('input', e=>{
  cmpElo=+e.target.value; $('cmpval').textContent=cmpElo;
  if(cmpOn) scheduleProbe();
});
async function refreshCompare(){
  if(!API || !cur || cur.game_over) return;
  const want=`${cur.fen}|${elo}|${cmpElo}`;
  const d = await API.compare_policy(elo, cmpElo);
  if(!d || d.error) return;
  if(!cur || want!==`${cur.fen}|${elo}|${cmpElo}`) return;   // a move or another rating came first
  renderCompare(d);
}
function wdlRowHtml(tag, w){
  const W=Math.round(w.win*100), D=Math.round(w.draw*100), L=Math.max(0,100-W-D);
  return `<div class="wdlrow"><span class="wdltag">${tag}</span>`+
    `<div class="w" style="width:${W}%">${W>12?W+'%':''}</div>`+
    `<div class="d" style="width:${D}%">${D>12?D+'%':''}</div>`+
    `<div class="l" style="width:${L}%">${L>12?L+'%':''}</div></div>`;
}
// a scalar value head: the side to move's expected score against the rest
function scoreHtml(e, minLabel){
  const S=Math.round(e*100);
  return `<div class="w" style="width:${S}%">${S>minLabel?S+'%':''}</div>`+
    `<div class="l" style="width:${100-S}%"></div>`;
}
function valueRowHtml(tag, w, v){
  if(w) return wdlRowHtml(tag, w);
  if(!v) return '';
  return `<div class="wdlrow"><span class="wdltag">${tag}</span>${scoreHtml(v.expected, 12)}</div>`;
}
let lastCmp=null;             // last compare payload, so overlays can repaint it
function renderCompare(d){
  lastCmp=d;
  const box=$('policy'); box.innerHTML='';
  const abl=ablPolicy();      // the ablated pass runs at rating A; drawn as a third bar
  $('poltitle').textContent=`Policy · ${d.elo_a} (blue) vs ${d.elo_b} (green)`+
    (abl?` · ${ablData.label} ${ablData.word||'ablated'} (red)`:'');
  const rows=d.rows||[];
  rows.forEach(r=>{
    const dlt=(r.p_b-r.p_a)*100, cls=dlt>=0?'up':'down';
    const row=document.createElement('div');
    row.className='prow cmp';
    row.dataset.uci=r.uci;
    row.onclick=()=>openMoveLens(r.uci, r.san);
    const pAbl=abl?(abl[r.uci]||0):0;
    row.title=`${d.elo_a}: ${(r.p_a*100).toFixed(1)}% · ${d.elo_b}: ${(r.p_b*100).toFixed(1)}%`+
      (abl?` · ablated: ${(pAbl*100).toFixed(1)}%`:'');
    row.innerHTML=`<span class="san">${r.san}</span>`+
      `<span class="dualbar"><span class="bar a" style="width:${Math.max(1,r.p_a*100).toFixed(1)}%"></span>`+
      `<span class="bar b" style="width:${Math.max(1,r.p_b*100).toFixed(1)}%"></span>`+
      (abl?`<span class="bar r" style="width:${Math.max(1,pAbl*100).toFixed(1)}%"></span>`:'')+
      `</span>`+
      `<span class="pct delta ${cls}">${dlt>=0?'+':''}${dlt.toFixed(1)}</span>`;
    box.appendChild(row);
  });
  box.insertAdjacentHTML("beforeend",
    `<div class="snote" style="margin-top:5px">Δ = p(${d.elo_b}) − p(${d.elo_a})</div>`);
  const wdl=$('wdl'); wdl.classList.add('cmp');
  wdl.innerHTML = valueRowHtml(d.elo_a, d.wdl_a, d.value_a) + valueRowHtml(d.elo_b, d.wdl_b, d.value_b)
    + (abl?valueRowHtml('abl', ablData.wdl_abl, ablData.value_abl):'');
  $('actfile').textContent='';
  markLensedRows();
}

/* ---- move microscope: one move's depth curve + carrier-head grid ----
   Opens as a drawer from the bottom when a policy row is clicked. Curve = the
   move's logit after every sub-layer (the "snap"); grid = Δlogit from ablating
   every head, sign = ablated − clean (the app-wide convention: what the
   intervention did — negative means the head was supporting the move). */
const KIND_COL={emb:'#8a93a3',attn:'#f0a35e',mlp:'#6fb3ff',enc:'#5ac878'};
// final layer — excluded from carrier attribution (writes straight to the logits).
// Derived from the loaded model so it tracks the layer count across sizes.
function noCarrierLayer(){ return ((MODEL_INFO && MODEL_INFO.num_blocks) || 8) - 1; }
const MLMAX=4;                                     // how many moves you can overlay at once
const MLCOLORS=['#6ea8fe','#7bd88f','#f0a35e','#c98bff'];
let mlMoves=[];        // [{uci, san, color, steps, n_legal}] — the moves being compared
let mlPrimary=null;    // uci whose carrier-head grid + title are shown
let mlDataB=null;      // elo-B overlay (single-move mode only)
let mlGrid=null, mlGridKey=null, mlBusy=false, mlDirty=false;
let mlAuto=false;      // the move was picked by the page on load, not clicked
let mlAutoFen=null;    // the position it was picked on
let sweeping=false;    // a head sweep is running (its progress is polled, see showSweep)
// on CPU a model with more heads than this waits for a click before its sweep
// (BT4's 480 heads took 19 s on a 6-thread laptop CPU, Maia-3 5M's 64 took 0.4 s)
const SWEEP_AUTO_HEADS=128;
let mlNeu=null, mlNeuKey=null;     // carrier-neuron table of the primary move, cached like the grid
let mlTop=null, mlTopKey=null;     // the model's own top move at every readout point (logit lens)

function markLensedRows(){
  const cmap={}; mlMoves.forEach(m=>cmap[m.uci]=m.color);
  document.querySelectorAll('#policy .prow').forEach(r=>{
    const on = r.dataset.uci in cmap;
    r.classList.toggle('lensed', on);
    r.style.boxShadow = on ? ('inset 3px 0 0 '+cmap[r.dataset.uci]) : '';
  });
}
function openMoveLens(uci, san, auto=false){   // click toggles a move in/out of the comparison
  if(mpTab) mpOn(false);
  // drawer down: the first click replaces the page's own pick
  if(mlAuto && !auto && !$('mlens').classList.contains('open') && !mlMoves.some(m=>m.uci===uci)){ mlMoves=[]; mlPrimary=null; }
  mlAuto=auto;
  const i=mlMoves.findIndex(m=>m.uci===uci);
  if(i>=0 && !$('mlens').classList.contains('open')){    // analyzed already, drawer down: show it
    setDrawerOpen(true); updateMoveLens(); return;
  }
  if(i>=0){                            // already compared -> drop it
    mlMoves.splice(i,1);
    if(!mlMoves.length){ closeMoveLens(); return; }
    if(mlPrimary===uci) mlPrimary=mlMoves[0].uci;
  } else {
    if(mlMoves.length>=MLMAX) return;  // keep the chart readable
    const used=mlMoves.map(m=>m.color);
    const color=MLCOLORS.find(c=>!used.includes(c))||MLCOLORS[mlMoves.length%MLCOLORS.length];
    mlMoves.push({uci, san, color, steps:null, n_legal:0});
    if(auto) mlAutoFen=cur.fen;
    if(!mlPrimary) mlPrimary=uci;
  }
  if(!auto) setDrawerOpen(true);       // pull the microscope up; the layout above shrinks to make room
  markLensedRows();
  updateMoveLens();
}
function openMicroscope(){              // clicking the microscope's peek (no move needed)
  setDrawerOpen(true);
  if(mlMoves.length) updateMoveLens(); else showMicroscopeEmpty();
}
function showMicroscopeEmpty(){
  $('mlmove').innerHTML='';
  $('mlhint').textContent='click a move in the policy list';
  $('mllegend').innerHTML='';
  $('mlsvg').innerHTML='<text x="330" y="96" fill="#8b93a3" font-size="12" text-anchor="middle" '+
    'font-family="monospace">click a move in the policy list to analyze it</text>';
  $('ablgrid').innerHTML=''; $('mlnote').textContent='';
  $('nrows').innerHTML=''; $('nnote').textContent='';
  mlTop=null; mlTopKey=null;
}
function closeMoveLens(){ mlMoves=[]; mlPrimary=null; mlDataB=null;
  setDrawerOpen(false); markLensedRows(); showMicroscopeEmpty(); }
$('mlclose').onclick=closeMoveLens;
document.addEventListener('keydown', e=>{
  if(e.key!=='Escape') return;
  if($('guide').style.display==='flex') $('guide').style.display='none';
  else if($('mlens').classList.contains('open')) closeMoveLens();
});
$('guidebtn').onclick=()=>{ $('guide').style.display='flex'; };
/* simple play: hide every interp panel and stop asking the engine for them
   (updateAttention and updateMoveLens, which every panel refresh goes through,
   return early). Entering it drops the steer set and any ablation, so the
   engine plays the clean policy and no hidden overlay lingers on the chart. */
function setSimple(on){
  simple=!!on;
  document.body.classList.toggle('simple', simple);
  $('simplebtn').textContent = simple ? 'Interpretability Mode' : 'Simple Play';
  // the moves card sits under the board, or fills the right column in simple play
  if(simple) document.querySelector('.right').appendChild($('movescard'));
  else $('boardwrap').after($('movescard'));
  if(cur) renderBoard();     // the query ring comes and goes with the mode
  if(simple){
    setDrawerOpen(false);
    steerSet=[]; ablOn=false; nablOn=false;
    renderSteerBar(); updateAblation(); updateNeuronAblation();
  } else {
    // the policy chart missed the last moves; this also refreshes the panels.
    // Started in simple play, nothing was picked on load: pick the top move now
    probe().then(()=>{
      if(!simple && mlAutoFen===null && !mlMoves.length && cur && cur.policy && cur.policy.length) openMoveLens(cur.policy[0].uci, cur.policy[0].san, true);
    });
  }
  fitLayout();
}
$('simplebtn').onclick=()=>setSimple(!simple);

/* the light theme: a class on <html> that swaps the colour variables, remembered between visits */
function setLight(on){
  light=!!on;
  document.documentElement.classList.toggle('light', light);
  $('lightbtn').textContent = light ? 'Dark' : 'Light';
  try{ localStorage.setItem('theme', light ? 'light' : 'dark'); }catch(e){}
  renderAttention(); renderNeuron();       // the signed heatmaps are painted in JS
  if(mlGrid) renderAblGrid(mlGrid);
  if(mlNeu) renderNeurons(mlNeu);
}
$('lightbtn').onclick=()=>setLight(!light);
try{ if(localStorage.getItem('theme')==='light') setLight(true); }catch(e){}
$('guideclose').onclick=()=>{ $('guide').style.display='none'; };
$('guide').onclick=e=>{ if(e.target.id==='guide') $('guide').style.display='none'; };

// the running sweep's count, like "212 / 480 heads" (ablate_status takes no engine lock)
async function showSweep(){
  const s=await API.ablate_status();
  if(!sweeping || !s.total) return;
  $('mlnote').innerHTML=`<span class="mpbar"><i style="width:${100*s.done/s.total}%"></i></span>${s.done} / ${s.total} heads`;
}
async function updateMoveLens(){
  if(!API || !mlMoves.length || !cur || simple) return;
  if(mlBusy){ mlDirty=true; return; }   // a click landed mid-fetch -> pick it up when we finish
  mlBusy=true;
  try{
    do{
      mlDirty=false;
      if(cur.game_over){ closeMoveLens(); return; }
      // the page's own pick belongs to the position it was made on: dropped once the game moves on with the drawer down
      if(mlAuto && cur.fen!==mlAutoFen && !$('mlens').classList.contains('open')){ closeMoveLens(); return; }
      mlMoves = mlMoves.filter(m=>cur.legal_moves.includes(m.uci));   // drop any now-illegal
      if(!mlMoves.length){ closeMoveLens(); return; }
      if(!mlMoves.some(m=>m.uci===mlPrimary)) mlPrimary=mlMoves[0].uci;
      for(const m of mlMoves){                        // a depth curve for each compared move
        const d = await API.move_lens(elo, m.uci);
        if(d && !d.error){ m.steps=d.steps; m.n_legal=d.n_legal; if(d.san) m.san=d.san; }
      }
      mlDataB=null;                                   // elo-B overlay only for a lone move
      if(cmpOn && mlMoves.length===1){
        const b = await API.move_lens(cmpElo, mlMoves[0].uci);
        if(b && !b.error) mlDataB=b;
      }
      const tkey=`${cur.fen}|${elo}`;                  // top move per readout point (one forward)
      if(mlTopKey!==tkey){
        const rd = await API.residual(elo);
        if(rd && !rd.error){ mlTop=rd.moves; mlTopKey=tkey; }
      }
      drawMlChart();
      const pm=mlMoves.find(m=>m.uci===mlPrimary)||mlMoves[0];   // carrier heads = primary move
      const key=`${cur.fen}|${elo}|${pm.uci}`;
      const slow=MODEL_INFO.device==='cpu' && nb_heads()>SWEEP_AUTO_HEADS;
      if(mlGridKey===key) renderAblGrid(mlGrid);
      else if(mlAuto && slow){
        renderAblGrid(null);
        $('mlnote').innerHTML=`<button id="sweepbtn">Run the ${nb_heads()}-head sweep</button>`;
        $('sweepbtn').onclick=()=>{ mlAuto=false; updateMoveLens(); };
      } else {
        $('mlnote').textContent=`running the ${nb_heads()}-head ablation sweep…`;
        renderAblGrid(null);
        sweeping=true;
        const poll=setInterval(showSweep, 250);
        let g=null;
        try{ g = await API.ablate_grid(elo, pm.uci); }
        finally{ sweeping=false; clearInterval(poll); }
        if(g && !g.error){ mlGrid=g; mlGridKey=key; renderAblGrid(g); }
        else $('mlnote').textContent='sweep failed: '+((g && g.error)||'?');
      }
      if(mlNeuKey!==key){                                 // carrier neurons = primary move too
        $('nnote').textContent='one backward pass over every MLP neuron, then exact checks of the top ones…';
        renderNeurons(null);
        const nd = await API.carrier_neurons(elo, pm.uci);
        if(nd && !nd.error){ mlNeu=nd; mlNeuKey=key; renderNeurons(nd); }
        else $('nnote').textContent='causal neurons failed: '+((nd && nd.error)||'?');
      } else renderNeurons(mlNeu);
    } while(mlDirty);
    if(!mlMoves.length) showMicroscopeEmpty();     // closed while a fetch was out
  }catch(e){ console.warn('[lens] move microscope failed', e); }
  finally{ mlBusy=false; }
  markLensedRows();
}

function drawMlLegend(series){         // color key for the compared moves; click sets the grid
  const el=$('mllegend'); if(!el) return;
  if(series.length<2){ el.innerHTML=''; return; }
  el.innerHTML=series.map(m=>
    `<span class="mlchip${m.uci===mlPrimary?' pri':''}" data-uci="${m.uci}" style="--mlc:${m.color}">${m.san}</span>`).join('');
  el.querySelectorAll('.mlchip').forEach(c=>{
    c.onclick=()=>{ mlPrimary=c.dataset.uci; markLensedRows(); updateMoveLens(); };
  });
}
function drawMlChart(){
  const svg=$('mlsvg'); if(!svg) return;
  const series=mlMoves.filter(m=>m.steps);
  if(!series.length) return;
  const single=(series.length===1);
  const A=series[0].steps;                          // shared readout grid (x positions + labels)
  const B=(single && mlDataB) ? mlDataB.steps : null;
  // viewBox height follows the chart box's shape, so the chart fills the drawer (text stays unscaled)
  // (SVG elements have no offsetTop — measure with bounding rects; the open
  //  drawer's layout scale is identity, so rects are layout pixels here)
  const box=svg.parentElement, sr=svg.getBoundingClientRect(), brc=box.getBoundingClientRect();
  const bw=sr.width||brc.width||660, avail=brc.bottom-sr.top-4;
  const W=660, HH=Math.round(Math.max(222, Math.min(440, avail>40 ? W*avail/bw : 222)));
  svg.setAttribute('viewBox', `0 0 ${W} ${HH}`);
  // the chart is drawn in a 660-wide box and scaled to its panel, so its text is
  // sized in that box to come out at 10 px or more on screen, and the margins follow
  const fs=Math.max(9, 10*W/bw);
  const ML=Math.max(38, 3.3*fs+6), MR=12, MT=fs+7, MB=2*fs+44, iw=W-ML-MR, ih=HH-MT-MB;
  let lo=Infinity, hi=-Infinity;
  for(const m of series) for(const s of m.steps){ if(s.logit<lo)lo=s.logit; if(s.logit>hi)hi=s.logit; }
  if(B) for(const s of B){ if(s.logit<lo)lo=s.logit; if(s.logit>hi)hi=s.logit; }
  const pad=(hi-lo)*0.08||1; lo-=pad; hi+=pad;
  const X=i=>ML+iw*i/(A.length-1), Y=v=>MT+ih*(1-(v-lo)/(hi-lo));
  const tip=(s,n,pre)=>`${pre}${s.label} · logit ${s.logit.toFixed(2)} · p ${s.prob!=null?(s.prob*100).toFixed(1)+'%':'—'} · rank ${s.rank!=null?s.rank+'/'+n:'—'}`;
  let h='';
  for(const v of [lo+pad, (lo+hi)/2, hi-pad]){
    h+=`<line x1="${ML}" y1="${Y(v)}" x2="${W-MR}" y2="${Y(v)}" stroke="#262c37"/>`+
       `<text x="${ML-4}" y="${Y(v)+fs/3}" fill="#8b93a3" font-size="${fs}" text-anchor="end" font-family="monospace">${v.toFixed(1)}</text>`;
  }
  // the snap (first point of the final rank-1 run) only makes sense for a single move
  if(single){
    let snap=-1;
    if(A[A.length-1].rank===1){ snap=A.length-1; while(snap>0 && A[snap-1].rank===1) snap--; }
    if(snap>0){
      h+=`<line x1="${X(snap)}" y1="${MT}" x2="${X(snap)}" y2="${MT+ih}" stroke="#ff5d6c" stroke-dasharray="4 3"/>`+
         `<text x="${Math.min(X(snap)+4, W-MR-7.5*fs)}" y="${MT+fs+1}" fill="#ff5d6c" font-size="${fs}" font-family="monospace">top from ${A[snap].label}</text>`;
    }
  }
  const line=(S,color,wd)=>`<polyline fill="none" stroke="${color}" stroke-width="${wd}" points="${S.map((s,i)=>X(i)+','+Y(s.logit)).join(' ')}"/>`;
  if(B) h+=line(B,'#7bd88f',1.4);
  for(const m of series) h+=line(m.steps, m.color, m.uci===mlPrimary?2.2:1.5);
  if(single){                                       // writer-colored dots + hover detail
    A.forEach((s,i)=>{ h+=`<circle cx="${X(i)}" cy="${Y(s.logit)}" r="3.2" fill="${KIND_COL[s.kind]||'#fff'}"><title>${tip(s,series[0].n_legal,'')}</title></circle>`; });
    if(B) B.forEach((s,i)=>{ h+=`<circle cx="${X(i)}" cy="${Y(s.logit)}" r="2" fill="#7bd88f" opacity="0.85"><title>${tip(s,mlDataB.n_legal,'elo '+cmpElo+' · ')}</title></circle>`; });
  } else {                                          // one color per move
    for(const m of series) m.steps.forEach((s,i)=>{ h+=`<circle cx="${X(i)}" cy="${Y(s.logit)}" r="2.4" fill="${m.color}"><title>${tip(s,m.n_legal,m.san+' · ')}</title></circle>`; });
  }
  // Depth ticks: emb, aN/mN per layer, enc. Both sub-layers get a tick when they
  // fit; on deep models only the mN (end-of-layer) points are named, so the axis
  // stays readable and still reads one tick per layer.
  const perStep=iw/Math.max(1,A.length-1), tickAll=perStep>=2.2*fs;
  A.forEach((s,i)=>{
    if(!tickAll && s.kind==='attn') return;
    h+=`<text x="${X(i)}" y="${MT+ih+fs+5}" fill="#8b93a3" font-size="${fs}" text-anchor="middle" font-family="monospace">${s.label}</text>`;
  });
  // the model's own top move at each readout point: one segment per run of the
  // same move, colored like the compared move when it is one of them
  if(mlTop && mlTop.length===A.length){
    const y0=MT+ih+fs+13, sh=fs+5, half=perStep/2, cmap={}; series.forEach(m=>cmap[m.uci]=m.color);
    h+=`<text x="${ML-4}" y="${y0+fs}" fill="#8b93a3" font-size="${fs}" text-anchor="end" font-family="monospace">top</text>`;
    let i=0;
    while(i<A.length){
      let j=i; while(j+1<A.length && mlTop[j+1].uci===mlTop[i].uci) j++;
      const x0=Math.max(ML, X(i)-half), x1=Math.min(W-MR, X(j)+half), mv=mlTop[i], col=cmap[mv.uci];
      h+=`<rect x="${x0}" y="${y0}" width="${x1-x0}" height="${sh}" rx="2" fill="${col||'#262c37'}" opacity="${col?0.45:1}">`+
         `<title>${A[i].label}${j>i?'–'+A[j].label:''}: top move ${mv.san||mv.uci||'—'}</title></rect>`;
      const lab=mv.san||mv.uci||'';
      if(lab && (x1-x0) >= lab.length*0.62*fs+4)
        h+=`<text x="${(x0+x1)/2}" y="${y0+fs}" fill="${col||'#8b93a3'}" font-size="${fs}" text-anchor="middle" font-family="monospace">${lab}</text>`;
      i=j+1;
    }
  }
  if(single && B) h+=`<text x="${W-MR}" y="${MT-4}" font-size="${fs}" text-anchor="end" font-family="monospace"><tspan fill="#6ea8fe">━ ${elo}</tspan> <tspan fill="#7bd88f">━ ${cmpElo}</tspan></text>`;
  svg.innerHTML=h;
  const pm=series.find(m=>m.uci===mlPrimary)||series[0];
  $('mlhint').textContent = series.length>1 ? 'click a move chip to switch the heads and neurons to it' : 'click more policy moves to compare, up to 4';
  $('mlmove').innerHTML=`<b>${pm.san}</b> <span class="sub">${(MODEL_INFO&&MODEL_INFO.conditioning===false)?'':'elo '+elo+((single&&B)?' vs '+cmpElo:'')}</span>`;
}

function renderAblGrid(g){
  const el=$('ablgrid'); if(!el) return;
  el.innerHTML='';
  const nb=g ? g.deltas.length : ((MODEL_INFO&&MODEL_INFO.num_blocks)||8),
        nh=g ? g.deltas[0].length : ((MODEL_INFO&&MODEL_INFO.num_heads)||8);
  // Size the grid (num_heads columns × one row per layer) to its third of the
  // drawer: cells as large as possible while the whole grid fits inside the
  // drawer's height (set by fitLayout from the board's position) and a share of
  // the width. Scales across model sizes (6/8/16/32 heads); .mlgridbox scrolls
  // if a huge model still overflows.
  const cs=gridCell(nh, nb);
  const gridW=16+nh*cs+nh;  // 16px label col + nh cells + nh 1px gaps
  el.style.gridTemplateColumns = '16px repeat('+nh+','+cs+'px)';
  el.style.gridTemplateRows    = '14px repeat('+nb+','+cs+'px)';
  el.style.width=gridW+'px';
  // Pin the box (and thus #mlnote, which would otherwise ask for its whole
  // sentence on one line and stretch the box wider) to exactly the grid's width.
  const box=$('mlgridbox'); if(box) box.style.width=Math.max(300, gridW)+'px';
  // The final layer writes straight into the logits, so ablating its heads always
  // looks like a huge Δ and drowns out the earlier structure — leave it out of the
  // carrier attribution (color scale + "strongest" pick), just dim it in the grid.
  const NO_CARRIER_LAYER=noCarrierLayer();
  const skip=L=>L===NO_CARRIER_LAYER;
  let m=1e-9, sL=-1, sH=-1;
  if(g) g.deltas.forEach((row,L)=>{ if(skip(L)) return;
    row.forEach((v,hh)=>{ const a=Math.abs(v); if(a>m){ m=a; sL=L; sH=hh; } }); });
  el.appendChild(Object.assign(document.createElement('div'),{className:'agc agl'}));
  // column labels overlap once the cells get small (32 heads in a third of the drawer): then label every 4th
  for(let hh=0;hh<nh;hh++){ const d=document.createElement('div'); d.className='agc agl'; d.textContent=(cs>=16||hh%4===0)?'h'+hh:''; el.appendChild(d); }
  for(let L=0;L<nb;L++){
    const lb=document.createElement('div'); lb.className='agc agl'; lb.textContent='L'+L; el.appendChild(lb);
    for(let hh=0;hh<nh;hh++){
      const d=document.createElement('div'); d.className='agc cell'+(skip(L)?' excl':'');
      if(g){
        const v=g.deltas[L][hh];
        if(skip(L)){
          d.title=`L${L}·h${hh}  Δ ${v>=0?'+':''}${v.toFixed(2)} · last layer, excluded`;
        } else {
          d.style.background=divmap(v/m);
          d.title=`L${L}·h${hh}  Δ ${v>=0?'+':''}${v.toFixed(2)} — ${v<0?'supports':'suppresses'} ${g.san}`;
          if(L===sL && hh===sH) d.classList.add('strong');
        }
        d.dataset.l=L; d.dataset.h=hh;
        if(steerHas('head', L, hh)) d.classList.add('picked');
        d.onclick=((L2,H2)=>(ev)=>{           // jump the attention panel to this head, or pick it for steering
          if(steerPick || ev.shiftKey){ steerToggle('head', L2, H2); return; }
          attLayer=L2; attHead=H2;
          const info=MODEL_INFO||{};
          buildChips('layerChips', info.num_blocks||8, L2, i=>{ attLayer=i; updateAttention(); });
          buildChips('headChips',  info.num_heads ||8, H2, i=>{ attHead=i; updateAttention(); });
          updateAttention();
        })(L,hh);
      } else d.style.background='var(--chart-bg)';
      el.appendChild(d);
    }
  }
  if(g && sL>=0) $('mlnote').innerHTML=
    `base logit ${g.base_logit.toFixed(2)} · strongest L${sL}·h${sH} `+
    `${g.deltas[sL][sH]>=0?'+':''}${g.deltas[sL][sH].toFixed(2)}`+KEY;
}

// cell size for a drawer grid (the causal heads, the top neurons): as large as
// fits a third of the width and the drawer's height, less head, labels, note
function gridCell(nCols, nRows){
  const vw=window.innerWidth||1400, dh=($('mlens')&&$('mlens').clientHeight)||300;
  const maxW=Math.min(vw*0.30, 520), maxH=Math.max(90, dh-132);
  return Math.max(9, Math.floor(Math.min((maxW-16)/nCols, (maxH-14)/nRows)));
}

function nb_heads(){ const i=MODEL_INFO||{}; return (i.num_blocks||8)*(i.num_heads||8); }

/* ---- carrier neurons: the table under the head grid's convention ----
   One row per unit, strongest first: L·n, an 8×8 footprint of where on the board
   the unit's removal would move the logit (canonical squares mapped back to the
   real board, drawn in the board's orientation), the one-pass estimate and the
   exact re-measurement. Sign as everywhere: blue = carrier, orange = suppressor. */
function renderNeurons(d){
  const el=$('nrows'); if(!el) return;
  el.innerHTML='';
  if(!d || !cur) return;
  let m=1e-9; for(const t of d.top) for(const v of t.squares){ const a=Math.abs(v); if(a>m)m=a; }
  const f=v=>(v>=0?'+':'−')+Math.abs(v).toFixed(2), cls=v=>v<0?'neg':'pos';
  d.top.forEach((t,k)=>{
    const row=document.createElement('div'); row.className='nrow'+(k===0?' strong':'')+(IS_BOARD?'':' nofp');
    const ex=t.exact;
    row.innerHTML=`<span>L${t.layer}·n${t.neuron}</span>`;
    if(IS_BOARD){                                      // its per-square footprint, as a mini-board
      const cv=document.createElement('canvas'); cv.width=8; cv.height=8;
      const ctx=cv.getContext('2d');
      for(let r=0;r<8;r++) for(let c=0;c<8;c++){
        ctx.fillStyle=divmap(t.squares[realToCanon(sqName(r,c), cur.turn)]/m); ctx.fillRect(c,r,1,1);
      }
      row.appendChild(cv);
    }
    row.insertAdjacentHTML('beforeend',
      `<span class="${cls(t.est)}">Δ ${f(t.est)}</span>`+
      `<span class="${ex==null?'dim':cls(ex)}">${ex==null?'':'exact '+f(ex)}</span>`);
    row.title=`layer ${t.layer} neuron ${t.neuron}`+(IS_BOARD?` · acts most at ${canonToReal(t.peak, cur.turn)}`:'')+` · `+
      `${(ex!=null?ex:t.est)<0?'supports':'suppresses'} ${d.san} · click to open it in the neuron panel`;
    row.dataset.l=t.layer; row.dataset.n=t.neuron;
    if(steerHas('neuron', t.layer, t.neuron)) row.classList.add('picked');
    row.onclick=(ev)=>{ if(steerPick || ev.shiftKey){ steerToggle('neuron', t.layer, t.neuron); return; }
      nLayer=t.layer; nIdx=t.neuron; updateNeuron(); };
    el.appendChild(row);
  });
  renderNet();
  $('nnote').innerHTML=`base logit ${d.base_logit.toFixed(2)} · ${d.n_layers}×${d.n_neurons} neurons scored`+KEY;
}

/* ---- the network diagram: input squares, one column of dots per MLP layer, output.
   The selected layer's dots are its most active units on this position (from
   neurons_overview); other columns show the same count faintly. Carrier units of
   the microscope's primary move get a colored ring. ---- */
function renderNet(){
  const svg=$('netsvg'); if(!svg) return;
  const info=MODEL_INFO||{}; const nb=(neurOv&&neurOv.n_layers)||info.num_blocks||8;
  const N=(neurOv&&neurOv.n_neurons)||info.mlp_dim||512;
  // x: 0–28 index gutter (0 and N−1), input squares at 36, layer columns 54–206, outputs at 226
  const W=240, H=200, top=14, bot=172, left=36, right=220, rows=11, fs=10.5;
  const colX=i=>54+(206-54)*i/Math.max(1,nb-1);
  const every=Math.ceil((String(nb-1).length+1.6)*0.6*fs/(colX(1)-colX(0)));    // layer labels that fit side by side
  const rowY=j=>top+(bot-top)*j/Math.max(1,rows-1);
  const yOf=n=>top+(bot-top)*n/Math.max(1,N-1);      // a unit's height = its index / total
  const carriers={}; if(mlNeu) mlNeu.top.forEach(t=>{ carriers[t.layer+':'+t.neuron]=t; });
  let h='';
  // the net's skeleton: faint evenly spaced dots and links, input squares, output circles
  for(let L=0;L<nb-1;L++) for(let j=0;j<rows;j+=2) for(let k=0;k<rows;k+=4)
    h+=`<line x1="${colX(L)}" y1="${rowY(j)}" x2="${colX(L+1)}" y2="${rowY(k)}" stroke="#262c37" stroke-width="0.6"/>`;
  [1,2,rows-3,rows-2].forEach(j=>{ h+=`<rect x="${left-3}" y="${rowY(j)-3}" width="6" height="6" fill="none" stroke="#8b93a3" stroke-width="0.8"/>`;
    h+=`<line x1="${left+3}" y1="${rowY(j)}" x2="${colX(0)}" y2="${rowY(j)}" stroke="#262c37" stroke-width="0.6"/>`; });
  h+=`<text x="${left}" y="${rowY(Math.floor(rows/2))+3}" fill="#8b93a3" font-size="${fs}" text-anchor="middle" font-family="monospace">⋮</text>`;
  [rows*0.38, rows*0.62].forEach(j=>{ h+=`<circle cx="${right+6}" cy="${rowY(j)}" r="3.5" fill="none" stroke="#8b93a3" stroke-width="0.8"/>`;
    h+=`<line x1="${colX(nb-1)}" y1="${rowY(Math.round(j))}" x2="${right+2}" y2="${rowY(j)}" stroke="#262c37" stroke-width="0.6"/>`; });
  h+=`<text x="${left}" y="${H-8}" fill="#8b93a3" font-size="${fs}" text-anchor="middle" font-family="monospace">in</text>`;
  h+=`<text x="${right+6}" y="${H-8}" fill="#8b93a3" font-size="${fs}" text-anchor="middle" font-family="monospace">out</text>`;
  // the index axis, in its own gutter left of the input squares
  h+=`<text x="2" y="${top+4}" fill="#8b93a3" font-size="${fs}" font-family="monospace">0</text>`;
  h+=`<text x="2" y="${bot+4}" fill="#8b93a3" font-size="${fs}" font-family="monospace">${N-1}</text>`;
  h+=`<line x1="9" y1="${top+10}" x2="9" y2="${bot-10}" stroke="#3a4252" stroke-width="0.6" stroke-dasharray="1.5 2"/>`;
  // one column per MLP layer, top = unit 0, bottom = unit N-1
  for(let L=0;L<nb;L++){
    const sel=(L===nLayer), units=(neurOv&&neurOv.layers[L])||[];
    let m=1e-9; for(const u of units) if(u.peak>m) m=u.peak;
    h+=`<g class="lcol" data-l="${L}">`;
    h+=`<rect class="colhit" x="${colX(L)-5}" y="${top-8}" width="10" height="${bot-top+16}" rx="3" fill="${sel?'rgba(110,168,254,.16)':'rgba(0,0,0,0.001)'}"/>`;
    for(let j=0;j<rows;j++) h+=`<circle cx="${colX(L)}" cy="${rowY(j)}" r="2" fill="#262c37"/>`;
    // the layer's most active units on this position, each at its own index's height
    for(const u of units){
      if(sel && u.neuron===nIdx) continue;                 // drawn last, on top
      const car=carriers[L+':'+u.neuron];
      h+=`<circle class="unit" data-l="${L}" data-n="${u.neuron}" cx="${colX(L)}" cy="${yOf(u.neuron)}" r="${sel?3:2.2}" `+
         `fill="${sel?viridis(0.35+0.65*u.peak/m):'#3a4252'}"`+(car?` stroke="${car.est<0?'#6fb3ff':'#f0a35e'}" stroke-width="1.2"`:'')+`>`+
         `<title>L${L} · n${u.neuron} · peak ${u.peak.toFixed(1)}${car?' · causal Δ '+(car.est>=0?'+':'')+car.est.toFixed(2):''}</title></circle>`;
    }
    if(sel){                                               // the lit unit, at index/total
      const u=units.find(x=>x.neuron===nIdx), car=carriers[L+':'+nIdx];
      h+=`<circle class="unit" data-l="${L}" data-n="${nIdx}" cx="${colX(L)}" cy="${yOf(nIdx)}" r="4.2" `+
         `fill="${u?viridis(0.35+0.65*u.peak/m):'#8b93a3'}" stroke="${car?(car.est<0?'#6fb3ff':'#f0a35e'):'#ff5d6c'}" stroke-width="1.6">`+
         `<title>L${L} · n${nIdx}${u?' · peak '+u.peak.toFixed(1):''}${car?' · causal Δ '+(car.est>=0?'+':'')+car.est.toFixed(2):''}</title></circle>`;
    }
    h+=`<text x="${colX(L)}" y="${H-8}" fill="${sel?'#6ea8fe':'#8b93a3'}" font-size="${fs}" text-anchor="middle" font-family="monospace">${(L%every===0||sel)?'L'+L:''}</text>`;
    h+=`</g>`;
  }
  svg.innerHTML=h;
  // click a dot = that unit; click anywhere else in a column = the unit at that height
  svg.querySelectorAll('.lcol').forEach(g=>{ g.onclick=e=>{
    const L=+g.dataset.l, dot=e.target.closest('.unit');
    nLayer=L;
    if(dot) nIdx=+dot.dataset.n;
    else {
      const pt=svg.createSVGPoint(); pt.x=e.clientX; pt.y=e.clientY;
      const p=pt.matrixTransform(svg.getScreenCTM().inverse());
      nIdx=Math.round(Math.max(0, Math.min(1, (p.y-top)/(bot-top)))*(N-1));
    }
    updateNeuron();
  }; });
}

/* re-fit the layout and the carrier-head grid to the window */
window.addEventListener('resize', ()=>{
  fitLayout();
  if(mlGrid && $('mlens').classList.contains('open')) renderAblGrid(mlGrid);
  if($('mlens').classList.contains('open')) drawMlChart();
  if(mpTab && $('mlens').classList.contains('open')){ renderMpGrid(); renderMpUnit(); }
  renderStrip();
});

</script>
</body>
</html>
"""

# Inject the piece set (the only Python in this module): python-chess's built-in
# cburnett SVGs (by Colin M.L. Burnett) as data URIs.
import base64 as _b64
import json as _json
import chess.svg as _svg


def _uri(fragment):
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45">' + fragment + "</svg>"
    return "data:image/svg+xml;base64," + _b64.b64encode(svg.encode()).decode()


PIECE_URI = {sym: _uri(frag) for sym, frag in _svg.PIECES.items()}
INDEX_HTML = INDEX_HTML.replace("__PIECE_URI__", _json.dumps(PIECE_URI))


# Inject the app guide: app_guide.md as HTML. Just the markdown the guide uses —
# a bold line is a section heading, "-" lines are a list; screenshots (and their
# captions) are left out, since the app itself is on screen.
import html as _html
import re as _re
from pathlib import Path as _Path


def _inline(t):
    t = _html.escape(t, quote=False)
    t = _re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = _re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    return _re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", t)


def _guide_html(md):
    out, para, items, skip = [], [], [], False

    def flush():
        if para:
            out.append(f"<p>{_inline(' '.join(para))}</p>"); para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + "</ul>"); items.clear()

    for ln in md.splitlines():
        ln = ln.strip()
        if skip and ln.startswith("*") and not ln.startswith("**"):
            skip = False; continue          # a screenshot's caption
        skip = ln.startswith("![")
        if not ln or ln.startswith(("#", "![")):
            flush()
        elif _re.fullmatch(r"\*\*[^*]+\*\*", ln):
            flush(); out.append(f"<h3>{_html.escape(ln[2:-2])}</h3>")
        elif ln.startswith("-"):
            if para: flush()
            items.append(ln[1:].strip())
        else:
            if items: flush()
            para.append(ln)
    flush()
    return "\n".join(out)


INDEX_HTML = INDEX_HTML.replace(
    "__GUIDE_HTML__", _guide_html((_Path(__file__).parent / "app_guide.md").read_text(encoding="utf-8")))
