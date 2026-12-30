// Forge AI Assistant — floating chat panel wired to a local LLM (llama-server) or Claude.
// The LLM can read every visible control on the current tab, change values,
// trigger generation (juggling VRAM automatically), and look at images.

(function () {
    'use strict';

    // The page keeps a record of every control and hands them over by name.
    const FU = window.fastui;

    let messages = [];        // OpenAI-format chat history (system prompt is rebuilt every call)
    let pendingImages = [];   // dataURLs attached to the next user message
    let busy = false;
    let panelEverOpened = false;   // watchdog cadence gate
    let statusTimer = null;
    let autoSee = true;   // auto-attach source/result images
    let lastSeen = {};    // hashes of images already in the chat, keyed per tab
    let detectionLocked = true;   // LOCKED BY DEFAULT — a good mask is protected until the AI proves it needs changing
    let sawMask = false;          // must inspect the mask (get_image mask) before unlocking detection
    let referenceImage = null;    // user-uploaded reference/target image, pinned in context
    let sentImageUrls = new Set(); // images already in the server's KV cache (survives the VRAM juggle) — status shows only NEW images as "reading"

    // start (or hibernate-wake) the LLM. A fresh process (pid in the response)
    // means the KV cache is cold — forget which images the server has seen.
    async function startLLM() {
        const st = await apiJSON('/forge-ai/textgen/start', { model: currentModel() }, 300000);
        if (st && st.pid) sentImageUrls = new Set();
        return st;
    }

    // Detection settings are the SAM search params — locking them prevents the
    // model from wrecking a good mask by re-tuning it (a repeated failure mode).
    function isDetectionControl(label) {
        return /detection prompt|box threshold|mask expand|\bsam(?!pl)|segment anything|dino/i.test(label);
    }

    // Images and generation history are tracked PER TAB — switching tabs must
    // not make the other tab's gallery look like a brand-new result.
    function seenKey(which) { return currentTabName() + ':' + which; }

    function hashStr(s) {
        let h = 5381;
        for (let i = 0; i < s.length; i += 97) h = ((h << 5) + h + s.charCodeAt(i)) >>> 0;
        return h + ':' + s.length;
    }

    // Capture source + result and return parts for any image not yet seen by the LLM.
    async function autoImageParts() {
        const parts = [];
        for (const which of ['source', 'result']) {
            let img = null;
            try { img = await captureImage(which); } catch (e) { /* ignore */ }
            if (!img) continue;
            const h = hashStr(img);
            if (h === lastSeen[seenKey(which)]) continue;
            lastSeen[seenKey(which)] = h;
            if (which === 'source') {
                // new source image: re-arm the lock (protect the default detection)
                // and remind the AI to verify before touching it
                detectionLocked = true;
                parts.push({ type: 'text', text: '[attached by the page: the input picture]' });
            } else {
                // a result we haven't seen = the user ran a generation themselves
                const tabNow = currentTabName();
                const rec = recordGeneration(snapshotSettings());
                const runEntry = settingsHistory.find(x => x.n === rec.n);
                if (runEntry) runEntry.img = img;
                parts.push({
                    type: 'text',
                    text: `[attached by the page: the newest result, run ${rec.n} on ${tabNow}, made by the user]` +
                        (rec.diff.length ? ` Changed since the run before: ${rec.diff.map(d => d.length > 300 ? d.slice(0, 300) + '…' : d).join('; ')}.` : '')
                });
            }
            parts.push({ type: 'image_url', image_url: { url: img } });
        }
        return parts;
    }

    // ------------------------------------------------------------- utils

    // Browsers throttle page timers hard in unfocused tabs (Chrome: down to
    // 1/minute), which stalls generation polling and LLM restarts when the
    // user switches away. Worker timers are exempt — route all sleeps there.
    let timerWorker = null;
    const timerCallbacks = new Map();
    let timerSeq = 0;
    try {
        const src = 'onmessage=e=>setTimeout(()=>postMessage(e.data.id),e.data.ms)';
        timerWorker = new Worker(URL.createObjectURL(new Blob([src], { type: 'text/javascript' })));
        timerWorker.onmessage = (e) => {
            const cb = timerCallbacks.get(e.data);
            if (cb) { timerCallbacks.delete(e.data); cb(); }
        };
    } catch (err) {
        console.warn('[forge-ai] worker timers unavailable, falling back to page timers', err);
    }

    function sleep(ms) {
        if (!timerWorker) return new Promise(r => setTimeout(r, ms));
        return new Promise(r => {
            const id = ++timerSeq;
            timerCallbacks.set(id, r);
            timerWorker.postMessage({ id: id, ms: ms });
        });
    }

    // Every request gets a timeout — a hanging fetch (e.g. a chat request
    // orphaned by a mid-flight model unload) must fail loudly, never freeze
    // the queue forever.
    async function apiJSON(url, body, timeoutMs) {
        const ctl = new AbortController();
        const tmo = setTimeout(() => ctl.abort(), timeoutMs || 30000);
        try {
            const opt = body !== undefined
                ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: ctl.signal }
                : { signal: ctl.signal };
            const r = await fetch(url, opt);
            if (!r.ok) throw new Error(url + ' -> HTTP ' + r.status);
            return await r.json();
        } catch (e) {
            if (e.name === 'AbortError') throw new Error(url + ' timed out after ' + Math.round((timeoutMs || 30000) / 1000) + 's');
            throw e;
        } finally {
            clearTimeout(tmo);
        }
    }

    function visible(el) {
        return el && el.offsetParent !== null && el.getBoundingClientRect().width > 0;
    }

    function activeTabRoot() {
        if (typeof get_uiCurrentTabContent === 'function') {
            const t = get_uiCurrentTabContent();
            if (t) return t;
        }
        return gradioApp();
    }

    // The tabs at the top, not those inside one ("Resize to", ControlNet units).
    function topTabButtons() {
        const tabs = gradioApp().getElementById('tabs');
        if (!tabs) return [];
        return [...tabs.querySelectorAll('[role=tab], .tab-nav button')]
            .filter(b => b.closest('.tabs, #tabs') === tabs);
    }

    function tabBtnSelected(b) {
        return b.classList.contains('selected') || b.getAttribute('aria-selected') === 'true';
    }

    function currentTabName() {
        const sel = topTabButtons().find(tabBtnSelected);
        return sel ? sel.textContent.trim() : 'unknown';
    }

    async function switchTab(tabName, subtabName) {
        return FU.openTab(tabName, subtabName);
    }

    // ------------------------------------------------------ control scan

    // Builds a registry of every visible input on the current tab:
    // sliders, number fields, textareas, dropdowns, checkboxes, radio groups.
    function scanControls(rootOverride) {
        return FU.controls(rootOverride && rootOverride.id);
    }

    // ---------------------------------------- generation settings history

    // Snapshot of every control's value per generation, so the AI knows what
    // changed between results and can revert changes that made things worse.
    let genCounter = 0;
    const settingsHistory = [];   // [{n, snap: {label: value}}]

    function snapshotSettings() {
        const snap = {};
        for (const c of allControls()) {
            if (!LORA_EDITOR.test(c.label)) snap[c.label] = String(c.get() ?? '');
        }
        return snap;
    }

    function diffSettings(prevSnap, curSnap) {
        const changes = [];
        for (const k of Object.keys(curSnap)) {
            if (prevSnap && k in prevSnap && prevSnap[k] !== curSnap[k]) {
                changes.push(`${k}: ${prevSnap[k]} → ${curSnap[k]}`);
            }
        }
        return changes;
    }

    function recordGeneration(snap) {
        genCounter++;
        const tab = currentTabName();
        const prev = [...settingsHistory].reverse().find(e => e.tab === tab);
        const diff = prev ? diffSettings(prev.snap, snap) : [];
        settingsHistory.push({ n: genCounter, tab: tab, snap: snap, diff: diff, verdict: null, note: '' });
        if (settingsHistory.length > 20) settingsHistory.shift();
        persistRuns();
        return { n: genCounter, diff: diff };
    }

    function persistRuns() {
        botAutosave();
        // images stay in-memory only (too big for sessionStorage)
        try {
            sessionStorage.setItem('fai_runs', JSON.stringify(
                { genCounter: genCounter, settingsHistory: settingsHistory },
                (k, v) => k === 'img' ? undefined : v
            ));
        } catch (e) { /* quota */ }
    }

    // Compact per-run history injected into every system prompt so the AI can
    // see the whole trajectory: what changed each run and how it was judged.
    function runLogSection() {
        if (!settingsHistory.length) return '';
        const short = t => t.length > 160 ? t.slice(0, 160) + '…' : t;
        return 'RUNS so far (number, tab, what was changed for it, how it turned out):\n' + settingsHistory.slice(-10).map(e =>
            `- ${e.n} (${e.tab}): ${e.diff?.length ? e.diff.map(short).join('; ') : 'same settings as before, or the first'}${e.verdict ? ` => ${e.verdict}${e.note ? ', ' + e.note : ''}` : ''}`).join('\n');
    }

    // Restore the settings that produced generation #n (default: the one
    // before the latest — i.e. undo whatever the latest generation changed).
    async function revertTo(n) {
        let entry;
        if (n) entry = settingsHistory.find(s => s.n === Number(n));
        else entry = settingsHistory[settingsHistory.length - 2] || settingsHistory[settingsHistory.length - 1];
        if (!entry) return 'no settings snapshot available to revert to';
        if (entry.tab && entry.tab !== currentTabName()) {
            return `generation #${entry.n}'s settings belong to the "${entry.tab}" tab, but you are on "${currentTabName()}" — switch_tab there first, then revert`;
        }
        const controls = allControls();
        let reverted = 0;
        for (const [label, val] of Object.entries(entry.snap)) {
            const c = controls.find(x => x.label === label);
            if (!c || String(c.get() ?? '') === val) continue;
            try {
                await c.set(val);
                reverted++;
                sysMsg(`↩ ${label} → ${val}`);
            } catch (e) { /* skip unsettable */ }
        }
        return reverted ? null : 'The settings already are those of that run.';
    }

    const isUnitSwitchOn = c => c.kind === 'checkbox' && /^controlnet unit \d+( > enabled?)?$/i.test(c.label)
        && String(c.get()).toLowerCase() === 'true';

    function findControl(controls, label) {
        const want = String(label).toLowerCase();
        // A BARE "prompt" / "negative prompt" means the tab's own prompt box and
        // nothing else. The substring rule below matches any label CONTAINING
        // the word, in DOM order, so on a page carrying Replacer, SUPIR and a
        // detection prompt it happily typed the user's positive prompt into
        // whichever came first -- observed landing in Replacer, which also
        // opened that tab. Forge gives the real ones stable ids
        // (<tab>_prompt / <tab>_neg_prompt), so resolve those directly.
        if (/^(positive |negative )?prompt$/.test(want.trim())) {
            const negative = /negative/.test(want);
            const canonical = controls.find(c => {
                if (!c.el || c.kind !== 'text') return false;
                const box = c.el.closest('[id$="_prompt"], [id$="_neg_prompt"]');
                if (!box) return false;
                const isNeg = /_neg_prompt$/.test(box.id);
                return negative ? isNeg : !isNeg;
            });
            if (canonical) return canonical;
        }
        // "Section > Control" entries must never fuzzy-match the Section's own
        // toggle ("Hires. fix > Denoising strength" vs the "Hires. fix" checkbox)
        const sectionOf = want.split(' > ')[0].trim();
        // a ControlNet unit is switched on in its header, which bears the unit's name
        const unit = /^(controlnet unit \d+) > enabled?$/.exec(want.trim());
        if (unit) {
            const own = controls.find(c => c.kind === 'checkbox' && c.label.toLowerCase() === unit[1]);
            if (own) return own;
        }
        const lastSeg = want.split(' > ').pop().trim();
        return controls.find(c => c.label.toLowerCase() === want)
            || controls.find(c => c.label.toLowerCase().includes(want))
            // reverse-substring is collision-prone with section-prefixed labels
            // ("Hires. fix > Resize width to" must NEVER match "Width") — only
            // allow it for labels long enough to be distinctive, and only when
            // the control label is a PREFIX of the final path segment: mid/
            // suffix hits are how "… Do not use detection prompt if …" once
            // wrote "true" into the Detection prompt box and "… > Override
            // positive prompt" wiped the main Positive prompt
            || controls.find(c => c.label.length >= 10
                && c.label.toLowerCase() !== sectionOf
                && lastSeg.startsWith(c.label.toLowerCase()));
    }

    // Fields of the LoRA editor and leftovers: not settings of a picture.
    const LORA_EDITOR = /^(Description|Notes|Activation text|Preferred|Base model|Unused)\b|^Negative prompt #/;

    /** The open tab's settings, and those in the bar at the top. */
    function allControls() {
        const list = scanControls();
        return list.concat(FU.controls('quicksettings').map(c => ({ ...c, bar: true, label: c.label === 'UI' ? 'Mode' : c.label })));
    }

    /** The switch that turns on the section a setting is in ("Hires. fix > Upscaler"). */
    function sectionSwitch(label) {
        const name = label.includes(' > ') && label.split(' > ')[0], list = name ? allControls() : [];
        const own = list.find(c => c.label === name && c.kind === 'checkbox') ||
            list.find(c => c.kind === 'checkbox' && c.label.startsWith(name + ' > ') && /> enabled?\b/i.test(c.label));
        return own && own.label !== label ? own : null;
    }

    function topBarValue(label) {
        return FU.controls('quicksettings').find(c => c.label === label)?.get() || '';
    }

    function optionsOf(c) {
        return (c.options || (c.comp?.props.choices || []).map(x => x[0])).map(String).filter(Boolean);
    }

    function settingLine(c) {
        let v = String(c.get() ?? ''), extra = '';
        if (v.length > 1500) v = v.slice(0, 1500) + '…';
        const options = c.kind === 'dropdown' || c.kind === 'radio' || c.kind === 'tab' ? optionsOf(c) : [];
        if (c.kind === 'slider') extra = ` (${c.min} to ${c.max}, step ${c.step})`;
        else if (c.kind === 'checkbox') extra = ' (switch)';
        else if (options.length) extra = options.join(' | ').length <= 450 ? ` (options: ${options.join(' | ')})` : ` (${options.length} options, see list_options)`;
        return `- "${c.label}" = ${c.kind === 'text' || !v ? JSON.stringify(v) : v}${extra}`;
    }

    /** What the model sees of the settings. Sections that are switched off take one line. */
    function controlsListing(controls) {
        const whole = /replacer|extras/i.test(currentTabName()), sections = new Map(), top = [], bar = [];
        for (const c of controls) {
            const s = c.label.includes(' > ') ? c.label.split(' > ')[0] : null;
            if (s && !c.bar) sections.set(s, { inside: [...(sections.get(s)?.inside || []), c] });
        }
        for (const c of controls) {
            if (c.bar) { if (!c.hidden) bar.push(c); } else if (sections.has(c.label)) sections.get(c.label).self = c;
            else if (!c.label.includes(' > ') && !LORA_EDITOR.test(c.label)) top.push(c);
        }
        const lines = [...top.filter(c => c.kind === 'text'), ...top.filter(c => c.kind !== 'text')].map(settingLine);
        for (const [name, { self, inside }] of sections) {
            const own = self || inside.find(c => c.kind === 'checkbox' && /> enabled?\b/i.test(c.label));
            const on = own && String(own.get()) === 'true';
            if (on || /^(hires\. fix|controlnet unit 0)$/i.test(name) || (whole && !own)) {
                lines.push(...(self ? [settingLine(self)] : []), ...inside.map(settingLine));
            } else {
                lines.push(self ? `- "${name}" = false (switch, ${inside.length} settings inside, see show_section)` : `- section "${name}"${own ? ', off' : ''} (${inside.length} settings inside, see show_section)`);
            }
        }
        if (bar.length) lines.push('Bar at the top (for all tabs):', ...bar.map(settingLine));
        return lines.join('\n');
    }

    // ------------------------------------------------------ image capture

    async function toDataURL(source, maxDim) {
        maxDim = maxDim || 1024;
        let w, h, draw;
        if (source instanceof HTMLCanvasElement) {
            w = source.width; h = source.height;
            draw = (ctx, W, H) => ctx.drawImage(source, 0, 0, W, H);
        } else {
            const img = new Image();
            img.crossOrigin = 'anonymous';
            await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = source.src; });
            w = img.naturalWidth; h = img.naturalHeight;
            draw = (ctx, W, H) => ctx.drawImage(img, 0, 0, W, H);
        }
        const scale = Math.min(1, maxDim / Math.max(w, h));
        const c = document.createElement('canvas');
        c.width = Math.round(w * scale); c.height = Math.round(h * scale);
        draw(c.getContext('2d'), c.width, c.height);
        return c.toDataURL('image/jpeg', 0.9);
    }

    // All images in the visible gallery (result + greyscale mask + masked
    // composite when the return-mask options are on), deduped, in order.
    async function captureGallery() {
        const root = activeTabRoot();
        const seen = new Set();
        const out = [];
        for (const im of [...root.querySelectorAll('[id*="gallery"] img')].filter(visible)) {
            if (seen.has(im.src)) continue;
            seen.add(im.src);
            try { out.push(await toDataURL(im, 768)); } catch (e) { /* skip broken */ }
            if (out.length >= 6) break;
        }
        return out;
    }

    async function captureImage(which) {
        const root = activeTabRoot();
        const area = el => { const r = el.getBoundingClientRect(); return r.width * r.height; };

        if (which === 'result') {
            const imgs = [...root.querySelectorAll('[id*="gallery"] img')].filter(visible);
            return imgs.length ? toDataURL(imgs[0]) : null;
        }
        // source: prefer the inpaint canvas
        const maskCanvases = [...root.querySelectorAll('[id*="maskimg"] canvas, [id*="image"] canvas')].filter(visible);
        const canvases = maskCanvases.length ? maskCanvases : [...root.querySelectorAll('canvas')].filter(visible);
        if (which === 'source' && canvases.length) {
            canvases.sort((a, b) => area(b) - area(a));
            return toDataURL(canvases[0]);
        }
        // results, previews and LoRA cards are pictures too, but not the input
        const anyImgs = [...root.querySelectorAll('img')].filter(v => visible(v) && !v.closest('#fai-panel, [id*="gallery"], [id*="preview" i], [class*="preview" i], [id*="extra_networks"], .card'));
        if (anyImgs.length) {
            anyImgs.sort((a, b) => area(b) - area(a));
            return toDataURL(anyImgs[0]);
        }
        return null;
    }

    // Read the inpaint mask straight off the canvas the user painted on.
    //
    // The alternative was Forge's return_mask/return_mask_composite options,
    // which append extra images to the gallery after a run. That costs a
    // settings change, puts a solid black frame next to every result (which
    // reads as a failed generation), and only ever shows the mask AFTER
    // generating -- too late to catch a bad selection. ForgeCanvas keeps the
    // picture in an <img id="image_*"> and the strokes in a separate
    // <canvas id="drawingCanvas_*">, so both are already in the page: compose
    // them here and the model sees the selection live, before a single step
    // has run, with nothing about the user's setup changed.
    async function captureInpaintMask() {
        const root = activeTabRoot();
        const draw = [...root.querySelectorAll('canvas[id^="drawingCanvas_"]')]
            .filter(visible).sort((a, b) => (b.width * b.height) - (a.width * a.height))[0];
        if (!draw || !draw.width || !draw.height) return null;

        // Nothing painted yet? Say so rather than handing over an empty frame
        // and letting the model read meaning into it.
        try {
            const g = draw.getContext('2d', { willReadFrequently: true });
            const px = g.getImageData(0, 0, draw.width, draw.height).data;
            let painted = false;
            for (let i = 3; i < px.length; i += 4) {
                if (px[i] > 8) { painted = true; break; }
            }
            if (!painted) return null;
        } catch (e) { /* tainted canvas — carry on and let them look */ }

        const bg = [...root.querySelectorAll('img[id^="image_"]')]
            .filter(v => visible(v) && v.naturalWidth)[0];
        const c = document.createElement('canvas');
        c.width = draw.width;
        c.height = draw.height;
        const ctx = c.getContext('2d');
        ctx.fillStyle = '#000';
        ctx.fillRect(0, 0, c.width, c.height);
        if (bg) {
            try { ctx.drawImage(bg, 0, 0, c.width, c.height); } catch (e) { /* cross-origin */ }
        }
        // the strokes over the picture: the region is unmistakable and the
        // surrounding image gives the model something to judge it against,
        // which a bare greyscale mask does not
        ctx.globalAlpha = 0.55;
        ctx.drawImage(draw, 0, 0, c.width, c.height);
        ctx.globalAlpha = 1;
        return toDataURL(c, 1024);
    }

    // ------------------------------------------------------ generation

    function findGenerateButton() {
        const root = activeTabRoot();
        let btn = [...root.querySelectorAll('button[id$="_generate"]')].find(visible);
        if (!btn) {
            btn = [...root.querySelectorAll('button')].find(b =>
                visible(b) && /^(generate|run)$/i.test(b.textContent.trim()));
        }
        return btn;
    }

    // Returns true if we actually observed the job running. Forge can spend
    // 60s+ loading model weights and running detection BEFORE progress
    // registers — declaring "done" too early restarts the LLM mid-generation
    // and the two fight over VRAM.
    async function waitForGeneration() {
        const started = Date.now();
        let sawActive = false;
        setActivity('🎨 waiting for the generation to start (Forge may be cold-loading its model)…');
        // phase 1: wait up to 240s for the job to appear. The FIRST generation
        // after a VRAM juggle makes Forge reload the whole checkpoint from disk,
        // which on a big SDXL/Flux model can take minutes.
        while (Date.now() - started < 240000) {
            try {
                const p = await apiJSON('/sdapi/v1/progress?skip_current_image=true');
                if (p.state && (p.state.job_count > 0 || p.progress > 0)) { sawActive = true; break; }
                const secs = Math.round((Date.now() - started) / 1000);
                if (secs >= 10) setActivity(`🎨 Forge loading its model / preparing… (${secs}s)`);
            } catch (e) { /* forge busy — keep waiting */ }
            await sleep(1000);
        }
        // phase 2: wait for it to finish (max 30 min); transient fetch errors
        // count as "still running", never as done
        while (Date.now() - started < 1800000) {
            try {
                const p = await apiJSON('/sdapi/v1/progress?skip_current_image=true');
                const active = p.state && (p.state.job_count > 0 || p.progress > 0);
                if (active) {
                    sawActive = true;
                    setActivity(`🎨 generating… ${Math.round((p.progress || 0) * 100)}%`);
                } else if (sawActive) {
                    setActivity('');
                    return true;
                } else {
                    setActivity('');
                    return false;   // 90s and it never started
                }
            } catch (e) { /* keep waiting */ }
            await sleep(1000);
        }
        setActivity('');
        return sawActive;
    }

    async function waitForLLM(timeoutMs) {
        const started = Date.now();
        while (Date.now() - started < (timeoutMs || 300000)) {
            try {
                const s = await apiJSON('/forge-ai/status');
                if (s.textgen_api_ready && s.model_loaded && !s.sleeping) { setActivity(''); return true; }
                const secs = Math.round((Date.now() - started) / 1000);
                if (s.textgen_api_ready) setActivity(`⏳ loading the model… (${secs}s)`);
                else if (s.textgen_proc) setActivity(`⏳ the model is starting… (${secs}s)`);
                else setActivity(`⏳ waiting for the model… (${secs}s)`);
            } catch (e) { /* forge busy, keep polling */ }
            await sleep(500);
        }
        setActivity('');
        return false;
    }

    // ----------------------------------------------- auto-restore watchdog

    // When the user runs a generation themselves, the server-side hook kills
    // the model to free VRAM and sets stopped_for_gen. This watchdog notices,
    // waits for the job to finish (two consecutive idle checks), and restarts
    // the LLM.
    let cycleInProgress = false;
    let restoring = false;
    let idleChecks = 0;
    let lastLoaded = null;   // tracks server-side restores so we can announce them

    async function watchdog() {
        try {
            const s = await apiJSON('/forge-ai/status');
            let genActive = false, genProgress = 0;
            try {
                const p = await apiJSON('/sdapi/v1/progress?skip_current_image=true');
                genActive = !!(p.state && (p.state.job_count > 0 || p.progress > 0));
                genProgress = p.progress || 0;
            } catch (e) { /* progress unavailable — treat as idle */ }

            // steady state bar
            if (genActive) setSteady(`🎨 Forge generating… ${Math.round(genProgress * 100)}%`);
            else if (s.sleeping) setSteady('🌙 LLM hibernated — VRAM free, memory intact (~1.5s wake)');
            else if (s.textgen_api_ready && s.model_loaded) setSteady('🟢 LLM running — ready');
            else if (s.stopped_for_gen && s.auto_restore) setSteady('⏸ LLM parked for generation — auto-restore pending');
            else if (s.textgen_api_ready) setSteady('🌙 server warm — model unloaded (fast start)');
            else if (s.textgen_proc) setSteady('⏳ llama-server starting…');
            else setSteady('⚪ LLM off');

            // chat notices on state transitions — but not during our own
            // cycles/turns, whose messages already narrate what's happening
            const loadedNow = !!(s.textgen_api_ready && s.model_loaded);
            if (!cycleInProgress && !restoring && !busy) {
                if (lastLoaded === false && loadedNow) sysMsg('LLM is back (auto-restored after your generation).');
                else if (lastLoaded === true && !loadedNow && s.stopped_for_gen) sysMsg('Your generation is using the VRAM — LLM parked, will auto-restore after.');
            }
            lastLoaded = loadedNow;

            // pull any live operator guidance (cheap, keeps takeover responsive)
            refreshGuidance();

            // stranded queued messages (e.g. after a transient failure): drain
            // whenever we're idle and not deliberately paused
            if (sendQueue.length && !busy && !restoring && !cycleInProgress && !queuePaused) processQueue();

            // the state bar above always updates; everything below only when idle
            if (cycleInProgress || restoring || busy) return;

            // client-side restore fallback (server usually beats us to it)
            if (!s.stopped_for_gen || !s.auto_restore) { idleChecks = 0; return; }
            if (genActive) { idleChecks = 0; return; }
            idleChecks++;
            if (idleChecks < 2) return;   // debounce: user may queue another gen
            idleChecks = 0;
            restoring = true;
            sysMsg('Your generation freed the VRAM — restarting the LLM…');
            await startLLM();
            const ok = await waitForLLM(300000);
            sysMsg(ok ? 'LLM is back. Send a message and I\'ll look at the new result.'
                      : 'The model did not start. Forge\'s console window says why.');
        } catch (e) {
            /* forge busy or mid-restart — try again next tick */
        } finally {
            restoring = false;
        }
    }

    // ----------------------------------------------------- blind judging

    // The model rates its own changes too favorably when it judges inside the
    // working conversation. So every new result is compared against the best
    // so far by a SEPARATE clean-context request: two images in random order,
    // no knowledge of what changed. That verdict is authoritative.
    let bestResult = null;   // { url, gen }

    function recentGoalText() {
        const texts = [];
        for (let i = messages.length - 1; i >= 0 && texts.length < 3; i--) {
            const m = messages[i];
            if (m.role !== 'user' || m.auto) continue;
            const t = Array.isArray(m.content)
                ? m.content.filter(p => p.type === 'text' && !p.text.startsWith('[')).map(p => p.text).join(' ')
                : String(m.content || '');
            if (t && !t.startsWith('[')) texts.unshift(t);
        }
        return texts.join(' | ').slice(0, 600) || 'improve the inpainted region realistically';
    }

    // Re-compress a dataURL to a smaller size — judge calls send 3 images at
    // once, and full-size images spike llama-server's vision memory enough to
    // crash it (observed: connection reset mid-judge).
    function shrinkDataUrl(url, maxDim, quality) {
        const q = quality || 0.85;
        return new Promise((resolve) => {
            const im = new Image();
            im.onload = () => {
                const scale = Math.min(1, maxDim / Math.max(im.width, im.height));
                if (scale >= 1) return resolve(url);
                const c = document.createElement('canvas');
                c.width = Math.round(im.width * scale);
                c.height = Math.round(im.height * scale);
                c.getContext('2d').drawImage(im, 0, 0, c.width, c.height);
                resolve(c.toDataURL('image/jpeg', q));
            };
            im.onerror = () => resolve(url);
            im.src = url;
        });
    }

    async function judgeOnce(newUrl, bestUrl, original, newIsA, names) {
        const content = [{
            type: 'text',
            text: `You compare two pictures, A and B, made for the same request: "${recentGoalText()}".
${original ? 'The first picture is the ORIGINAL they were made from. It is only there to compare with; do not judge it.\n' : ''}Look closely at each and list what is wrong with it, if anything:
- something the request asks for that is missing or wrong
- deformed or badly proportioned bodies; missing or extra fingers, limbs or parts
- melted, doubled or senseless shapes
- blurred, smeared or plastic surfaces
${original ? '- visible seams, or light and colour that do not fit the rest of the original\n' : ''}Then choose the one with the fewer and smaller faults. Say TIE only when you cannot tell them apart. End with exactly these two lines:
WINNER: A or B or TIE
REASON: the deciding difference in one sentence, calling them Picture A and Picture B`
        }];
        if (original) {
            content.push({ type: 'text', text: 'ORIGINAL:' });
            content.push({ type: 'image_url', image_url: { url: original } });
        }
        content.push({ type: 'text', text: 'Picture A:' });
        content.push({ type: 'image_url', image_url: { url: newIsA ? newUrl : bestUrl } });
        content.push({ type: 'text', text: 'Picture B:' });
        content.push({ type: 'image_url', image_url: { url: newIsA ? bestUrl : newUrl } });
        try {
            const resp = await apiJSON('/forge-ai/chat', {
                messages: [{ role: 'user', content: content }],
                max_tokens: 1200,
                think: false,       // it lists what it sees before it decides
                temperature: 0.1,
                judge: true,        // routes to slot 1 — never evicts the conversation's cached images in slot 0
            }, 600000);
            const w = /WINNER:\s*(A|B|TIE)/i.exec(resp.reply || '');
            if (!w) return null;
            const reason = ((/REASON:\s*([\s\S]+)/i.exec(resp.reply || '') || [])[1] || '').trim().slice(0, 200)
                // nobody else knows which one was A
                .replace(/\b(?:picture|attempt|image)\s+(A|B)\b/gi, (_, x) => names[(x.toUpperCase() === 'A') === newIsA ? 0 : 1]);
            if (/tie/i.test(w[1])) return { pick: 'tie', reason };
            return { pick: (w[1].toUpperCase() === 'A') === newIsA ? 'new' : 'best', reason };
        } catch (e) {
            return null;
        }
    }

    // Two passes with swapped image order — vision models have strong position
    // bias (a logged session picked "image 2" five times out of five). Only an
    // order-independent agreement counts; disagreement means no real difference.
    async function blindJudge(newUrl, newName) {
        if (!bestResult) return null;
        // The judge is a pure QUALITY inspector — it does NOT see the reference
        // (matching the reference is the main agent's job). Anchor = the source,
        // small, just so it knows what the original looked like.
        let sourceImg = null;
        try { sourceImg = await captureImage('source'); } catch (e) { /* none */ }
        if (sourceImg) sourceImg = await shrinkDataUrl(sourceImg, 512);
        // the two ATTEMPTS go near-full-res (1024) so artifacts are visible.
        const newSmall = await shrinkDataUrl(newUrl, 1024);
        const bestSmall = await shrinkDataUrl(bestResult.url, 1024);
        setActivity('⚖ comparing with the best one so far (1 of 2)…');
        const names = [newName, 'run ' + bestResult.gen];
        const p1 = await judgeOnce(newSmall, bestSmall, sourceImg, true, names);
        setActivity('⚖ comparing with the best one so far (2 of 2)…');
        const p2 = await judgeOnce(newSmall, bestSmall, sourceImg, false, names);
        setActivity('');
        if (!p1 && !p2) return null;
        if (p1 && p2) {
            if (p1.pick === 'new' && p2.pick === 'new') return { outcome: 'better', reason: p1.reason };
            if (p1.pick === 'best' && p2.pick === 'best') return { outcome: 'worse', reason: p1.reason };
            return { outcome: 'tie', reason: 'no clear difference' };
        }
        const p = p1 || p2;
        return { outcome: p.pick === 'new' ? 'better' : (p.pick === 'best' ? 'worse' : 'tie'), reason: p.reason };
    }

    // Read a real Forge/Python generation error from the UI (Gradio error
    // toasts, alert boxes). These signatures never appear in normal UI, so
    // they're a reliable failure signal — and the actual message tells the AI
    // exactly what went wrong (e.g. a wrong-arch ControlNet shape mismatch).
    const ERROR_SIG = /RuntimeError|OutOfMemoryError|CUDA (?:error|out of memory)|AssertionError|Traceback|shapes cannot be multiplied|mat1 and mat2|size mismatch|ValueError|TypeError|KeyError|Expected .* but got/;

    function scanForgeErrors() {
        const app = gradioApp();
        const nodes = app.querySelectorAll('.toast-wrap *, .toast-body, [class*="toast"], [role="alert"], .error, .gradio-html, #footer ~ *');
        const hits = [];
        nodes.forEach(n => {
            if (n.closest && n.closest('#fai-panel')) return;
            const t = (n.textContent || '').trim();
            if (t && t.length < 1200 && ERROR_SIG.test(t)) hits.push(t.replace(/\s+/g, ' '));
        });
        return hits;
    }

    function interpretForgeError(text) {
        if (/shapes cannot be multiplied|mat1 and mat2|size mismatch/.test(text)) {
            return 'A ControlNet or LoRA for another kind of model is in use. Set the ControlNet unit\'s Model to "None" so that Forge picks the right one, or switch it off.';
        }
        if (/out of memory|OutOfMemoryError|CUDA error/i.test(text)) {
            return 'The graphics card ran out of memory. A smaller picture or batch, or ControlNet off, needs less.';
        }
        return 'Correct what the message names before trying again.';
    }

    // Detect a broken/garbage result (near-uniform fill, or a saturated neon
    // wash — the signature of a misconfigured ControlNet) so we can handle it
    // as an ERROR before wasting judge calls on it. Returns a reason or null.
    function detectBrokenImage(dataUrl) {
        return new Promise((resolve) => {
            const im = new Image();
            im.onload = () => {
                try {
                    const n = 40;
                    const c = document.createElement('canvas');
                    c.width = n; c.height = n;
                    const ctx = c.getContext('2d');
                    ctx.drawImage(im, 0, 0, n, n);
                    const d = ctx.getImageData(0, 0, n, n).data;
                    let sum = 0, sum2 = 0, satHigh = 0, cnt = 0;
                    for (let i = 0; i < d.length; i += 4) {
                        const r = d[i], g = d[i + 1], b = d[i + 2];
                        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
                        sum += lum; sum2 += lum * lum; cnt++;
                        const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
                        const sat = mx === 0 ? 0 : (mx - mn) / mx;
                        if (sat > 0.6 && mx > 120) satHigh++;
                    }
                    const mean = sum / cnt;
                    const std = Math.sqrt(sum2 / cnt - mean * mean);
                    if (std < 10) return resolve('it is almost one flat colour');
                    if (satHigh / cnt > 0.85) return resolve('it is a wash of glaring colours');
                    resolve(null);
                } catch (e) { resolve(null); }
            };
            im.onerror = () => resolve(null);
            im.src = dataUrl;
        });
    }

    // Runs are only comparable with the same seed: from the second picture of a
    // request on, the seed of the one before is kept.
    async function keepSeed() {
        const c = allControls().find(x => x.kind === 'number' && /(^|> )seed$/i.test(x.label));
        if (!c || !/^(-1(\.0)?|)$/.test(String(c.get() ?? '').trim())) return '';
        let seed = null;
        try {
            const info = JSON.parse(F.comp('generation_info_' + (/img2img/i.test(currentTabName()) ? 'img2img' : 'txt2img')).value);
            seed = info.all_seeds?.[0] ?? info.seed;
        } catch (e) { /* no picture made on this tab */ }
        if (!Number.isInteger(seed) || seed < 0) seed = Math.floor(Math.random() * 2147483647);
        await c.set(seed);
        sysMsg(`🎲 seed kept at ${seed}, so the effect of a change can be seen`);
        return ` The seed is now fixed at ${seed} so that runs can be compared; set it to -1 for a different picture, and tell the user it is fixed when you finish.`;
    }

    // The full VRAM-juggle cycle: stop LLM -> generate -> restart LLM -> show result.
    // Never throws: every failure becomes a text the model can react to.
    async function generateCycle() {
        cycleInProgress = true;
        try {
            return await generateCycleInner();
        } catch (e) {
            sysMsg('Generate cycle error: ' + e.message);
            return [{ type: 'text', text: 'Making the picture went wrong: ' + e.message + '. It may or may not have been made; look with get_image before trying again.' }];
        } finally {
            cycleInProgress = false;
        }
    }

    async function generateCycleInner() {
        const btn = findGenerateButton();
        if (!btn) return [{ type: 'text', text: 'This tab has no Generate button.' }];

        // fingerprint the current result so we can tell if generation produced anything
        let before = null;
        try { before = await captureImage('result'); } catch (e) { /* no result yet */ }

        const seedNote = turnRuns ? await keepSeed() : '';

        const snapAtClick = snapshotSettings();   // the settings this generation will use

        // identical settings + fixed seed = the exact same image; catch it
        // before wasting a run
        const lastEntry = settingsHistory[settingsHistory.length - 1];
        if (lastEntry && lastEntry.tab === currentTabName() && !diffSettings(lastEntry.snap, snapAtClick).length) {
            const seedKey = Object.keys(snapAtClick).find(k => /(^|> )Seed(\s|$)/i.test(k));
            const seedVal = seedKey ? String(snapAtClick[seedKey]).trim() : '-1';
            if (seedVal !== '' && seedVal !== '-1') {
                return [{ type: 'text', text: `The settings are the same as for run ${lastEntry.n} and the seed is fixed (${seedVal}), so this would give the very same picture. Change something, or set Seed to -1 for a new one.` }];
            }
        }

        // Claude (API or Claude Code) is off-GPU, so no VRAM juggle: Forge keeps
        // its model loaded and we generate directly. Local model needs the juggle.
        const juggle = provider === 'local';
        if (juggle) {
            sysMsg('Making room on the graphics card…');
            setActivity('♻ freeing VRAM for Forge…');
            await apiJSON('/forge-ai/textgen/stop', {}, 90000);
        }

        const errsBefore = new Set(scanForgeErrors());
        btn.click();
        sysMsg(juggle ? 'Generating… (the model waits meanwhile)' : 'Generating…');
        const jobRan = await waitForGeneration();
        await sleep(1500);

        // ERROR HANDLING FIRST: if Forge threw a Python error, the generation
        // failed — read the real message and stop, before any judging.
        const newErrs = scanForgeErrors().filter(e => !errsBefore.has(e));
        if (newErrs.length) {
            const err = newErrs[0].slice(0, 400);
            sysMsg('⚠ Forge error: ' + err.slice(0, 120));
            // only the local provider was unloaded for the run (see juggle above);
            // restarting it with a cloud provider selected unloaded Forge's model
            if (juggle) { await startLLM(); await waitForLLM(300000); }
            return [{ type: 'text', text: `No picture was made. Forge reported: "${err}". ${interpretForgeError(newErrs[0])}` }];
        }

        // Poll the result gallery to SETTLE — its DOM can update a beat after the
        // job finishes, so a single early capture may grab the stale previous
        // image and be misread as "no change / failed". Retry until it differs
        // from `before` or we've given it enough time.
        let img = null;
        for (let i = 0; i < 8; i++) {
            try { img = await captureImage('result'); } catch (e) { /* retry */ }
            if (img && (!before || hashStr(img) !== hashStr(before))) break;
            await sleep(800);
        }
        const changed = img && (!before || hashStr(img) !== hashStr(before));

        if (!jobRan && !img) {
            sysMsg('⚠ The generation never started within 240s.');
            if (juggle) { await startLLM(); await waitForLLM(300000); }
            return [{ type: 'text', text: 'No picture was made: the run never started. Tell the user to look at the Forge page.' }];
        }

        if (juggle) {
            sysMsg('Done. Waking the model…');
            await startLLM();
            const ok = await waitForLLM(300000);
            if (!ok) { sysMsg('The model did not come back in time. Forge\'s console window says why.'); return null; }
        } else {
            sysMsg('Done. Looking at the result…');
        }

        // A completed job (no Forge error above) with a real image is a SUCCESS.
        // Only genuinely-empty gallery is a failure — the fragile hash-compare is
        // NO LONGER used to declare failure (it caused false "generation failed").
        if (!img) {
            return [{ type: 'text', text: 'The run ended without a picture. It may have been interrupted, or a download was turned down.' }];
        }

        // broken/garbage result (neon or flat) — a misconfigured ControlNet
        const broken = await detectBrokenImage(img);
        if (broken) {
            sysMsg('⚠ broken result detected — not judging it');
            const cnEnabled = scanControls().filter(isUnitSwitchOn);
            const hint = cnEnabled.length ? ` ${cnEnabled.map(c => c.label).join(' and ')} is on and the likely cause: lower its weight, or switch it off.` : '';
            return [{ type: 'text', text: `The run made a broken picture: ${broken}.${hint}` }];
        }

        lastSeen[seenKey('result')] = hashStr(img);
        const rec = recordGeneration(snapAtClick);
        turnRuns++;
        const entry = settingsHistory.find(x => x.n === rec.n);
        if (entry) entry.img = img;   // kept so the user can make it the best later

        // The first picture of a request is what the next ones have to beat,
        // unless the user named a best one. Only then is comparing worth the time.
        let verdict = '';
        if (turnRuns === 1) {
            if (!bestResult?.user) bestResult = { url: img, gen: rec.n };
        } else {
            const best = bestResult, j = best && await blindJudge(img, 'run ' + rec.n);
            if (j) {
                if (entry) {
                    entry.verdict = j.outcome === 'tie' ? 'mixed' : j.outcome;
                    entry.note = ('compared with ' + best.gen + ': ' + j.reason).slice(0, 150);
                    persistRuns();
                }
                if (j.outcome === 'better') {
                    bestResult = { url: img, gen: rec.n };
                    sysMsg(`⚖ run ${rec.n} is better than run ${best.gen}: ${j.reason}`);
                    verdict = ` Compared side by side without knowing which was which, it is better than run ${best.gen} (${j.reason}).`;
                } else if (j.outcome === 'worse') {
                    sysMsg(`⚖ run ${rec.n} is worse than run ${best.gen}: ${j.reason}`);
                    verdict = ` Compared side by side without knowing which was which, it is worse than run ${best.gen} (${j.reason}). If you go on, revert to ${best.gen} first and try something else.`;
                } else {
                    sysMsg(`⚖ run ${rec.n} is about as good as run ${best.gen}`);
                    verdict = ` Compared side by side it is about as good as run ${best.gen}. If you go on, try a different kind of change; if not, let the user choose.`;
                }
            }
        }
        return [
            {
                type: 'text',
                text: `Run ${rec.n} is done and its picture is attached.` +
                    (rec.diff.length ? ` Changed since the run before: ${rec.diff.map(d => d.length > 300 ? d.slice(0, 300) + '…' : d).join('; ')}.` : '') +
                    (changed ? '' : ' It looks the same as the picture before.') + seedNote + verdict +
                    ` That is picture ${turnRuns}${turnGoal > 1 ? ' of ' + turnGoal : ''} for this request.` + (turnRuns < turnGoal ? '' : turnGoal === 1 ? ' If the user asked for just one, tell them how it came out and stop here.' : ' Tell the user how it came out and stop here.')
            },
            { type: 'image_url', image_url: { url: img } },
        ];
    }

    // ------------------------------------------------- checkpoint notes

    // Author-recommended settings per checkpoint, distilled from Civitai pages
    // and author notes. Matched against the loaded checkpoint name; the hit is
    // injected into the system prompt so the AI tunes for THIS model.
    const MODEL_NOTES = [
        {
            match: 'cyberrealistic_v80inpainting',
            notes: 'CyberRealistic v8 Inpainting (SD1.5, purpose-built for inpainting). DPM++ SDE Karras or DPM++ 2M Karras, ~30 steps, CFG 5, clip skip 1, 512x768 base. Natural short prompts, no quality-tag spam; neg: "worst quality, low quality, bad anatomy, bad hands, watermark, blurry". Denoise ~0.3 for refinement, 0.6-0.75 only when replacing content; keep masked region near 512px. VAE baked in — never load an external VAE. CFG above ~7 degrades realism.'
        },
        {
            match: 'cyberrealistic_v90',
            notes: 'CyberRealistic v9 (SD1.5). DPM++ SDE Karras or DPM++ 2M Karras, 30 steps, CFG 5, clip skip 1, 512x768 portrait native. Simple natural prompts, no "masterpiece/8k" prefixes; neg: "lowres, bad anatomy, bad hands, text, watermark, worst quality, low quality, jpeg artifacts, blurry". Keep CFG ~5 — higher loses realism. VAE baked in. img2img/hires denoise ~0.3.'
        },
        {
            match: 'epicrealism_pureevolution',
            notes: 'epiCRealism pureEvolution V5 (SD1.5). DPM++ SDE Karras for max realism / DPM++ 2M Karras for softer look, 20-30 steps, CFG 5, clip skip 1, 512x768. Short simple prompts — author says quality tags are unnecessary; neg: "cartoon, painting, illustration, (worst quality, low quality, normal quality:2)". CFG above 5-7 loses realism. img2img denoise ~0.35; artifacts → raise steps.'
        },
        {
            match: 'v1-5-pruned',
            notes: 'Vanilla SD 1.5 base. Euler a or DPM++ 2M Karras, 20-30 steps, CFG 7-7.5, 512x512 native (subject duplication above ~576px/side). Natural-language captions. NOT an inpainting model — masked inpaint at high denoise makes seams; suggest a dedicated inpainting checkpoint instead. Weak hands/faces vs finetunes.'
        },
        {
            match: 'cyberrealisticpony',
            notes: 'CyberRealistic Pony (SDXL Pony). DPM++ SDE Karras / DPM++ 2M Karras / Euler a, 30+ steps, CFG 5, clip skip 2, 896x1152 or 832x1216. Tag-style prompting with positive prefix "score_9, score_8_up, score_7_up," (recommended, optional); no source_/rating_ tags needed. Neg: "(worst quality:1.2), (low quality:1.2), (normal quality:1.2), lowres, bad anatomy, bad hands, watermarks". Keep CFG ~5. VAE baked in.'
        },
        {
            match: 'ponyrealism',
            notes: 'Pony Realism (SDXL Pony). Euler a or DPM2 a (DPM2 a best for detail) — author says AVOID DPM++ 2M Karras. 30+ steps, CFG 6-7, clip skip 2, >1024px. Danbooru tag style with prefix "score_9, score_8_up, score_7_up, BREAK"; use "female/male" not "woman/man". Neg: "score_4, score_5, score_6". Inpainting: author recommends denoise 0.77-0.79, mask blur 6. Keep prompt weights <=1.5.'
        },
        {
            match: 'epicrealismxl',
            notes: 'epiCRealism XL vXVII Crystal Clear (SDXL). DPM++ 2M SDE + Exponential, 30 steps, CFG 5, no clip skip, 1024x1024 / 832x1216. Natural-language photo prompts, no prefix; author advises starting with an EMPTY negative prompt on SDXL. Inpainting: works best with small denoise and multiple passes; poor at large-area replacement.'
        },
        {
            match: 'realvisxl',
            notes: 'RealVisXL V5 (SDXL). DPM++ SDE Karras 30+ steps or DPM++ 2M Karras 50+, CFG ~5-7, no clip skip, VAE baked. Natural language, photorealism focus. Neg: "(worst quality, low quality, illustration, 3d, 2d, painting, cartoons, sketch), open mouth". Hires: denoise 0.1-0.3, 1.1-1.5x.'
        },
        {
            match: 'juggernautxl',
            notes: 'Juggernaut XL (SDXL). DPM++ 2M SDE, 30-40 steps, CFG 3-6 (author: "less is more realistic"), no clip skip, 832x1216 portrait. Natural language; booru tags also work. Author: start with NO negative, add only what you actually see and don\'t want. Hires: denoise 0.3, 1.5x. Weak at text and distant faces.'
        },
        {
            match: 'chroma',
            notes: 'Chroma (de-distilled flux-schnell derivative; T5 only, REAL CFG). TWO REGIMES - check the prompt for a flash/speed LoRA tag (e.g. chroma-flash-heun) BEFORE touching settings. WITH the flash LoRA at 1.0: CFG must be exactly 1, the negative prompt is completely IGNORED (do not edit it, do NOT raise CFG to fix anything), Heun+Simple 8-16 steps or Euler 16-24. WITHOUT it: CFG ~4 (CFG 1 = out-of-focus mush), Beta scheduler, ~26 steps, DPM++ 2M or Euler, and a REAL negative prompt is REQUIRED (empty negative degrades badly - e.g. "blurry, motion blur, low quality, painting, watermark"). ALWAYS: the Distilled CFG slider is INERT for chroma (no guidance embedding) - never adjust it. Prompt in long natural-language sentences; tag lists work poorly and Pony score_9/score_8_up tags are meaningless - remove rather than add. Action verbs invite motion blur (counter: "frozen action, fast shutter speed"). Fine skin-detail tokens (freckles) become leopard-spot artifacts when the face is small in frame - close-ups only. Stay near 1MP (1024x1024, 896x1152).'
        },
    ];

    // User-defined per-checkpoint notes from Settings > AI Assistant (JSON array
    // of {match, notes}); kept out of the public code so personal model choices
    // stay in the local config. Malformed input is ignored.
    function userCheckpointNotes() {
        try {
            const raw = (window.opts && opts.forge_ai_checkpoint_notes) || '';
            if (!String(raw).trim()) return [];
            const arr = JSON.parse(raw);
            return Array.isArray(arr) ? arr.filter(x => x && x.match && x.notes) : [];
        } catch (e) { return []; }
    }

    function checkpointNotes(ckpt) {
        const c = (ckpt || '').toLowerCase();
        // user notes take priority over the built-in public defaults
        const hit = userCheckpointNotes().concat(MODEL_NOTES)
            .find(m => c.includes(String(m.match).toLowerCase()));
        return hit ? hit.notes : null;
    }

    // ---------------------------------------------------- learned memory

    // Notes the AI wrote for itself in past sessions (what worked, what
    // didn't) — persisted server-side, injected into every system prompt.
    let aiMemory = [];

    async function refreshMemory() {
        try { aiMemory = (await apiJSON('/forge-ai/memory')).notes || []; } catch (e) { /* keep old */ }
    }

    // Live guidance the operator (you, via this session, or the user) can set
    // mid-run to steer or take over the assistant — injected at the TOP of the
    // system prompt with highest priority. Cleared = normal behavior resumes.
    let liveGuidance = '';
    async function refreshGuidance() {
        try {
            const g = (await apiJSON('/forge-ai/guidance')).guidance || '';
            if (g !== liveGuidance) {
                liveGuidance = g;
                if (g) sysMsg('📌 live guidance updated by operator');
            }
        } catch (e) { /* keep old */ }
    }

    function memorySection() {
        if (!aiMemory.length) return '';
        const recent = aiMemory.slice(-40);
        return 'LEARNED NOTES from your past sessions (trust these — you wrote them when something was confirmed to work):\n'
            + recent.map(n => `- [${n.ts}${n.checkpoint ? ' | ' + n.checkpoint : ''}${n.tab ? ' | ' + n.tab : ''}] ${n.note}`).join('\n');
    }

    // Checkpoint architecture — from Forge's mode preset, falling back to the
    // checkpoint name. Drives which ControlNet models are allowed.
    let forgePreset = null;   // 'sd' | 'xl' | 'flux', fetched at load; the page knows of later changes
    let provider = 'local';   // 'local' | 'claude' | 'claude_code'

    function archOfCheckpoint() {
        const mode = gradioApp().querySelector('#quicksettings')?.dataset.mode
            || gradioApp().querySelector('#forge_ui_preset input:checked')?.value;
        if (mode === 'sd' || mode === 'xl' || mode === 'flux') return mode;
        if (forgePreset === 'sd' || forgePreset === 'xl' || forgePreset === 'flux') return forgePreset;
        const ck = (gradioApp().querySelector('#setting_sd_model_checkpoint input')?.value || '').toLowerCase();
        if (/flux|gguf/.test(ck)) return 'flux';
        if (/xl|pony|illustrious/.test(ck)) return 'xl';
        return 'sd';
    }

    // The kind of model a ControlNet file is for, where its name says so.
    function cnArchViolation(value) {
        const v = String(value).toLowerCase(), arch = archOfCheckpoint();
        const made = /flux/.test(v) ? 'flux' : /xl|kataragi|illustrious|pony/.test(v) ? 'xl' : /sd15|sd1\.5|v11/.test(v) ? 'sd' : null;
        const names = { flux: 'Flux', xl: 'SDXL', sd: 'SD 1.5' };
        return made && made !== arch ? `"${value}" is a ControlNet for ${names[made]}, and the page is in ${names[arch]} mode, so it cannot work here. Set the unit's Model to "None" and its Control Type to the kind wanted: Forge then picks the right one.` : null;
    }

    // ---------------------------------------------------------- tools

    const MAX_RUNS = 10;         // then it reports and asks
    let turnRuns = 0;            // pictures made for the user's newest message
    let turnGoal = 1;            // and how many it asks for
    let emptyPromptSaid = false; // said once per message, in case empty is meant

    const TOOLS = (() => {
        const text = d => ({ type: 'string', description: d }), number = d => ({ type: 'integer', description: d });
        const tool = (name, description, properties, required) => ({ type: 'function', function: { name, description, parameters: { type: 'object', properties: properties || {}, required: required || [] } } });
        return [
            tool('set', 'Change one setting. For several settings, call it several times in the same turn.', {
                label: text('The setting\'s name exactly as in SETTINGS, for example "Sampling steps" or "Hires. fix > Upscale by".'),
                value: text('The new value. true or false for a switch, one of the options for a list, the whole new text for a prompt.'),
                drop_loras: { type: 'boolean', description: 'Only for a prompt, and only true when the user asked to take a LoRA out. Otherwise <lora:...> tags left out of the text are put back.' },
            }, ['label', 'value']),
            tool('list_options', 'The choices of a list setting, when SETTINGS shows only how many there are.', { label: text('The setting\'s name.'), search: text('Show only choices containing this.') }, ['label']),
            tool('show_section', 'The settings inside a section that SETTINGS shows as a single line.', { section: text('The section\'s name.') }, ['section']),
            tool('list_loras', 'The LoRA files the user has, with their trigger words and usual weight. Look here before writing a <lora:name:weight> tag.', { search: text('Show only LoRAs whose name or trigger contains these words.') }),
            tool('generate', 'Press Generate on the open tab, wait, and see the picture. Only when the user asked you to make one, never as a step after changing settings.', {
                pictures_asked_for: number(`How many pictures the user's message asks for in total, counting the first: 0 if it does not ask for a picture (an opinion, a question, a changed setting), 1 for one picture, 3 for "make one and try 2 more times", ${MAX_RUNS} for "keep going until it is right".`),
            }, ['pictures_asked_for']),
            tool('get_image', 'Look at a picture. The newest result and the input picture are already sent to you when they change, so this is mostly for the inpaint mask.', {
                which: { type: 'string', enum: ['result', 'source', 'mask', 'gallery'], description: 'result: newest picture. source: input picture. mask: what is selected for inpainting. gallery: every picture in the results.' },
            }, ['which']),
            tool('revert', 'Put the settings of an earlier run back.', { to: number('The run\'s number. Without it: the run before the newest.') }),
            tool('get_settings', 'All settings a run was made with.', { gen: number('The run\'s number.') }, ['gen']),
            tool('verdict', 'Note how a run turned out, above all when the user says so.', {
                gen: number('The run\'s number.'), verdict: { type: 'string', enum: ['better', 'worse', 'mixed'] }, note: text('Why, in a few words.'),
                best: number('The run that later ones should be compared with from now on.'),
            }, ['gen', 'verdict']),
            tool('switch_tab', 'Open another tab. Its settings are listed on your next turn.', { tab: text('Name of the tab, for example "img2img".'), subtab: text('Name of a tab inside it, for example "Inpaint".') }, ['tab']),
            tool('click', 'Press a button, by the words on it or its tooltip. Not for Generate.', { label: text('The button\'s words or tooltip.') }, ['label']),
            tool('remember', 'Keep a short note for all later chats. Only for something the user confirmed or asked you to remember.', { note: text('One general, reusable sentence.') }, ['note']),
            tool('unlock_detection', 'Replacer tab only: allow changes to the detection settings. Look at the mask first.'),
            tool('lock_detection', 'Replacer tab only: protect the detection settings again.'),
        ];
    })();

    // ------------------------------------------------------ agent loop

    /** What stays the same from turn to turn, so the model reads it once. */
    function systemPrompt() {
        const own = String((window.opts && opts.forge_ai_task_guidance) || '').trim();
        return [
            liveGuidance ? '# Instruction for right now (comes before everything below)\n' + liveGuidance : '',
            `You are the assistant inside Forge, a program that makes pictures with Stable Diffusion 1.5, SDXL, Flux and Chroma models on the user's own computer. You see the page's settings and pictures, and you can change settings and make pictures with your tools. The user reads your replies in a small chat panel: keep them short and in plain words.

# What each message asks for
Decide this first, from the user's newest message:
- A question, an opinion, small talk: answer in words. Change nothing and make no picture. You may offer to make a change.
- A change to the settings or the prompt ("set", "turn on", "use", "change", "add to the prompt"): make exactly that change, then say in one sentence what is set now. Do not make a picture.
- A picture ("make", "draw", "generate", "try it", "run it", "show me"): set what it needs, call generate once, look at the result, say in one or two sentences how it came out, and stop. You may suggest a next step.
- To keep going until it is right, or for a number of tries: work in rounds. Each round, name the most important thing still wrong, change one or two settings that control it, and generate. Stop at the number of tries they gave, when it is right, or when two rounds in a row brought nothing: then tell them which run was best and what you tried.
If you cannot tell what they want and it makes a difference, ask one short question. Leave alone whatever they did not mention.

# Using your tools
- CURRENT STATE, at the end of the conversation, holds the live SETTINGS. It is written by the page, not by the user. Use names and options exactly as they appear there.
- Say that something is changed, or describe a picture, only after a tool result or an attached picture shows it. Never claim to have seen a mask you were not shown.
- When a tool answers with an error, read why, correct the call and try once more. If it fails again, tell the user what is in the way.
- The user's judgement of a picture outranks yours and the comparison's. When they say a run is good or the best, record it with verdict.

# Writing prompts
- The prompt decides WHAT is in the picture: subject, clothes, shape, pose, colours, light, style. Steps, CFG and denoising cannot add or reshape things.
- To change a prompt, write out the complete new text. Keep every part the user did not ask to change, and all <lora:name:weight> tags.
- Describe what should be seen. Things that must not appear go in the negative prompt, not into the prompt as "no ...".
- For more or less of something use (words:1.2), between 0.7 and 1.4. Never repeat words that are already there.

# Which setting does what
- Sampling steps: detail, up to a point. Past about 30 it mostly costs time.
- CFG scale: how strictly the prompt is followed. Too high looks burnt and hard.
- Seed: -1 gives a new picture each time. A fixed number keeps the picture, so the effect of a change can be seen.
- Width and height: SD 1.5 is made for about 512 to 768, SDXL, Flux and Chroma for about 1024. Too large for the model gives doubled people and bodies.
- Hires. fix: enlarges and redraws. Denoising strength 0.3 to 0.5 keeps the picture; the Latent upscalers need 0.55 or more or they stay blurry.
- Denoising strength in img2img and inpainting: how much may change. 0.2 to 0.4 touches up, 0.5 to 0.7 reworks, 0.85 to 1 replaces.
- Inpainting: "Only masked" redraws the area at full detail; more padding shows the model more of its surroundings, which helps proportions. Wrong thing in the area: change the prompt. Edges that show: mask blur, soft inpainting or padding.
- ControlNet makes the picture follow a pose, depth map or outlines. To use it: switch on "ControlNet Unit 0" and set its Control Type. That chooses the preprocessor and model by itself; if the model is missing, Forge offers to download it when the picture is made. On txt2img the unit needs a picture the user puts in it; in img2img it uses the input picture. Works with SD 1.5, SDXL and Flux. If a picture turns into noise or glaring colours after ControlNet was changed, that is the cause: lower its weight or switch it off.`,
            own ? '# The user\'s own way of working (follow it where it fits the request)\n' + own : '',
            memorySection(),
        ].filter(Boolean).join('\n\n');
    }

    const PROMPT_STYLE = {
        sd: 'SD 1.5: short comma-separated descriptions, most important first. A negative prompt helps.',
        xl: 'SDXL: short phrases or plain sentences. Pony and Illustrious models want comma-separated booru tags instead.',
        flux: 'Flux and Chroma: plain full sentences, no quality words such as "masterpiece". At CFG 1 the negative prompt does nothing, so say what should be there instead.',
    };

    const REPLACER_HELP = `HOW REPLACER WORKS:
- Detection prompt: the thing in the photo to be replaced, as it is now ("red shirt", "sunglasses"). It is a search, so never the wanted result.
- Positive prompt: what should be there instead. Negative prompt: what must not be there, such as the old thing.
- To swap something completely, denoising 0.85 to 1. To restyle the same thing, 0.4 to 0.6.
- The mask covers the thing being replaced; that is right. A badly drawn result is a matter of prompt, denoising or steps, not of the mask.
- Detection settings are protected. If the mask misses part of the thing, look at it with get_image mask, then unlock_detection, correct it (mostly Mask Expand), and lock_detection.`;

    /** What changes from turn to turn. It goes last, so everything before it stays in the model's memory. */
    function liveContext(controls) {
        const ckpt = topBarValue('Checkpoint') || gradioApp().querySelector('#setting_sd_model_checkpoint input')?.value || 'unknown';
        const notes = checkpointNotes(ckpt), arch = archOfCheckpoint(), tab = currentTabName();
        return [
            '[CURRENT STATE, written by the page. Nobody said this; answer the conversation above.]',
            `Open tab: ${tab}. Tabs: ${topTabButtons().map(b => b.textContent.trim()).join(', ')}.`,
            `Checkpoint: ${ckpt} (${arch === 'flux' ? 'Flux/Chroma' : arch === 'xl' ? 'SDXL' : 'SD 1.5'} mode).`,
            notes ? 'What works for this checkpoint: ' + notes : '',
            'Prompts for it: ' + PROMPT_STYLE[arch],
            /replacer/i.test(tab) ? REPLACER_HELP : '',
            referenceImage ? 'The user gave a REFERENCE IMAGE. Match only what they asked to take from it, not its background or anything else.' : '',
            /img2img/i.test(tab) && autoSee ? (lastSeen[seenKey('source')] ? 'An input picture is loaded.' : 'No input picture is loaded yet.') : '',
            maskVisibilityLine(),
            runLogSection(),
            'SETTINGS on this tab (name = value):',
            controlsListing(controls),
            newestRequest(),
        ].filter(Boolean).join('\n');
    }

    // A small model loses the request behind a long list of settings and starts
    // improving things nobody asked about, so the request is said again last.
    function newestRequest() {
        const m = [...messages].reverse().find(x => x.role === 'user' && !x.auto), said = m && textOf(m).trim();
        if (!said) return '';
        const quote = `"${said.length > 1500 ? said.slice(0, 1500) + '…' : said}"`;
        const rule = 'Questions and opinions want an answer in words, nothing else (which run was better or best: record it with verdict). "set", "change", "use", "add ... to the prompt" want only the settings changed; that is a complete job, and the user presses Generate when ready. Only "make", "show me", "try it with ..." ask for a picture; then call generate too. If there is no setting with the name they give, say so and change nothing.';
        if (messages[messages.length - 1] === m) return `[END OF CURRENT STATE]\nThe user's newest message: ${quote}\nDo what it asks for and nothing more. ${rule}`;
        return `[END OF CURRENT STATE]\nThe user has said nothing new. You are in the middle of this message: ${quote}\nWhat you did for it is above` +
            (turnRuns ? `. Pictures made for it so far: ${turnRuns}${turnGoal > 1 ? ' of ' + turnGoal : ''}${turnRuns > 1 ? ` (the first and ${turnRuns - 1} more)` : ''}. ${turnRuns < turnGoal ? 'Go on with the next one without asking, unless it is already right.' : turnGoal === 1 ? 'Go on only if the message asks for more than that.' : 'That is all of them.'}` : '.') +
            ` If it is done, tell the user in a sentence or two and call no more tools. ${rule}`;
    }

    function textOf(m) {
        return typeof m.content === 'string' ? m.content : (m.content || []).find(p => p.type === 'text')?.text || '';
    }

    // Say plainly whether the mask has been looked at: the model will otherwise
    // claim it has, and rule the selection out on that basis.
    function maskVisibilityLine() {
        if (!/img2img/i.test(currentTabName() || '')) return '';
        if (sawMask) return 'Inpaint mask: you have looked at it.';
        return gradioApp().querySelector('canvas[id^="drawingCanvas_"]')
            ? 'Inpaint mask: you have not looked at it. get_image with "mask" shows it, also before a run.' : '';
    }

    // Brace-scan every top-level {...} span in a string (string-literal aware).
    function extractJsonObjects(text) {
        const objs = [];
        let depth = 0, start = -1, inStr = false, esc = false;
        for (let i = 0; i < text.length; i++) {
            const ch = text[i];
            if (inStr) {
                if (esc) esc = false;
                else if (ch === '\\') esc = true;
                else if (ch === '"') inStr = false;
                continue;
            }
            if (ch === '"') { inStr = true; continue; }
            if (ch === '{') { if (depth === 0) start = i; depth++; }
            else if (ch === '}') {
                if (depth > 0) depth--;
                if (depth === 0 && start >= 0) { objs.push(text.slice(start, i + 1)); start = -1; }
            }
        }
        return objs;
    }

    // Tolerant tool extraction: any fenced block (multiple objects per block
    // allowed), plus bare inline {"tool": ...} objects outside fences, with
    // trailing-comma repair. Models fumble formats — dropping their tool calls
    // silently makes them think they changed things when nothing happened.
    function extractTools(text) {
        const candidates = [];
        const re = /```\w*\s*([\s\S]*?)```/g;
        let m;
        while ((m = re.exec(text)) !== null) candidates.push(...extractJsonObjects(m[1]));
        const outside = text.replace(/```[\s\S]*?```/g, '');
        for (const o of extractJsonObjects(outside)) {
            if (/"tool"\s*:/.test(o)) candidates.push(o);
        }
        const tools = [];
        for (const c of candidates) {
            let obj = null;
            try { obj = JSON.parse(c); }
            catch (e) {
                try { obj = JSON.parse(c.replace(/,\s*([}\]])/g, '$1')); } catch (e2) { /* unparseable */ }
            }
            if (obj && obj.tool) tools.push(obj);
        }
        return tools;
    }

    const settle = c => sleep(['radio', 'checkbox', 'dropdown', 'tab'].includes(c.kind) ? 250 : 30);

    /** Carry out one tool call. Returns what to tell the model; throws what went wrong. */
    async function runTool(name, args, images) {
        const controls = allControls();
        const need = label => {
            const c = findControl(controls, label);
            if (c) return c;
            const words = String(label).toLowerCase().split(/[^a-z0-9.]+/).filter(w => w.length > 2);
            const near = controls.filter(x => words.some(w => x.label.toLowerCase().includes(w))).slice(0, 8).map(x => `"${x.label}"`).join(', ');
            throw new Error(`There is no setting called "${label}" on this tab.` + (near ? ` Similar: ${near}` : ''));
        };
        const run = n => settingsHistory.find(x => x.n === Number(n)) || (() => { throw new Error(`There is no run ${n} in the run log.`); })();

        switch (name) {
        case 'set': {
            const c = need(args.label);
            let value = args.value, more = '';
            if (value === undefined || value === null) throw new Error('No value was given.');
            if (typeof value === 'object') value = Array.isArray(value) ? value.join(' || ') : JSON.stringify(value);
            const before = String(c.get() ?? ''), isPrompt = c.kind === 'text' && /prompt/i.test(c.label) && !/detection/i.test(c.label);
            if (detectionLocked && isDetectionControl(c.label)) {
                sysMsg(`🔒 left "${c.label}" alone: detection is locked`);
                throw new Error(`"${c.label}" is a detection setting, and those are protected. If the mask itself is wrong, look at it with get_image mask, then call unlock_detection. If only the result looks wrong, change the prompt, denoising or steps instead.`);
            }
            if (/detection prompt/i.test(c.label)) {
                const bad = String(value).toLowerCase().match(/\b(nude|naked|bare skin|nothing|removed|topless|bottomless)\b/);
                if (bad) throw new Error(`"${bad[1]}" is a wanted result. The detection prompt is a search in the photo as it is now, so name the thing to be replaced. What should be there instead goes into the positive prompt.`);
            }
            if (/controlnet.*> model$/i.test(c.label)) {
                const wrong = cnArchViolation(value);
                if (wrong) throw new Error(wrong);
            }
            // A rewritten prompt that leaves out <lora:...> unloads that LoRA, and
            // some models only work with theirs (Chroma at CFG 1 washes out).
            if (isPrompt && !/negative/i.test(c.label) && args.drop_loras !== true) {
                const kept = (String(value).match(/<lora:[^>]+>/gi) || []).map(t => t.split(':')[1].toLowerCase());
                const lost = (before.match(/<lora:[^>]+>/gi) || []).filter(t => !kept.includes(t.split(':')[1].toLowerCase()));
                if (lost.length) {
                    value = String(value).trimEnd() + ' ' + lost.join(' ');
                    sysMsg('🔗 kept ' + lost.join(' '));
                    more = ` ${lost.join(' ')} was missing from your text and was put back, because leaving it out unloads the LoRA.`;
                }
            }
            if (String(value) === before) return `"${c.label}" already was ${before.length > 60 ? 'exactly that' : JSON.stringify(before)}.`;
            await c.set(value);
            await settle(c);
            const after = findControl(allControls(), c.label) || c, now = String(after.get() ?? '');
            sysMsg(`⚙ ${c.label} → ${now}`);
            if (c.kind === 'slider' && +now !== parseFloat(value)) more += ` It goes from ${c.min} to ${c.max}.`;
            if (isUnitSwitchOn(after)) {
                const type = allControls().find(x => x.label === `${after.label} > Control Type`);
                if (type && /^all$/i.test(type.get())) more += ' Its Control Type is still "All", which chooses no model: set it to the kind wanted.';
            }
            const own = sectionSwitch(c.label);
            if (own && String(own.get()) !== 'true') more += ` It has no effect yet: "${own.label}" is switched off. Set that to true as well.`;
            return `"${c.label}" is now ${JSON.stringify(now.length > 400 ? now.slice(0, 400) + '…' : now)}. Before, it was ${JSON.stringify(before.length > 1500 ? before.slice(0, 1500) + '…' : before)}; set it to that if the user wants this undone.${more}`;
        }
        case 'list_options': {
            const c = need(args.label), all = optionsOf(c), w = String(args.search || '').toLowerCase();
            if (!all.length) throw new Error(`"${c.label}" is not a list.`);
            const hit = all.filter(x => x.toLowerCase().includes(w));
            return hit.length ? `"${c.label}" has ${hit.length === all.length ? all.length : `${hit.length} of ${all.length}`} choices${w ? ` with "${w}"` : ''}: ${hit.slice(0, 120).join(' | ')}${hit.length > 120 ? ' | … (use search)' : ''}` : `None of the ${all.length} choices contains "${w}".`;
        }
        case 'show_section': {
            const w = String(args.section || '').toLowerCase().trim();
            const inside = controls.filter(c => c.label.toLowerCase().startsWith(w + ' > ') || c.label.toLowerCase() === w);
            const list = inside.length ? inside : controls.filter(c => w && c.label.toLowerCase().split(' > ')[0].includes(w));
            if (!list.length) throw new Error(`There is no section called "${args.section}" on this tab.`);
            return list.map(settingLine).join('\n');
        }
        case 'list_loras': {
            const r = await apiJSON('/forge-ai/loras?search=' + encodeURIComponent(args.search || ''));
            if (!r.total) return args.search ? `No LoRA matches "${args.search}".` : 'There are no LoRA files.';
            return `${r.total} LoRAs${r.total > r.loras.length ? `, the first ${r.loras.length}` : ''}:\n` + r.loras.map(l =>
                `- ${l.name}${l.for ? ` (for ${l.for})` : ''}${l.weight ? `, weight ${l.weight}` : ''}${l.trigger ? `, trigger: ${l.trigger}` : ''}`).join('\n');
        }
        case 'generate': {
            // Counted here: a small model loses track and makes one too many. It
            // often says 1 for each of several, so 1 never stops anything.
            if (+args.pictures_asked_for === 0 && !turnRuns) throw new Error('No picture was made, because the message does not ask for one. Answer it in words.');
            turnGoal = Math.max(turnRuns ? turnGoal : 1, Math.min(MAX_RUNS, Math.round(+args.pictures_asked_for) || 1));
            if (turnGoal > 1 && turnRuns >= turnGoal && turnGoal < MAX_RUNS) throw new Error(`All ${turnGoal} pictures the user asked for are made. Tell them how they came out; they can ask for more.`);
            if (turnRuns >= MAX_RUNS) throw new Error(`That is ${MAX_RUNS} pictures for one request. Tell the user where things stand and ask whether to go on.`);
            if (!emptyPromptSaid && /txt2img/i.test(currentTabName()) && allControls().find(c => /^prompt$/i.test(c.label))?.get()?.trim() === '') {
                emptyPromptSaid = true;
                throw new Error('No picture was made, because the Prompt is empty. Set "Prompt" to what the user wants to see, then call this again.');
            }
            const parts = await generateCycle();
            if (!parts) throw new Error('The picture may be made, but the model did not come back in time.');
            images.push(...parts.filter(p => p.type === 'image_url'));
            const said = parts.filter(p => p.type === 'text').map(p => p.text).join('\n');
            if (!images.length) throw new Error(said);
            return said;
        }
        case 'get_image': {
            const add = u => images.push({ type: 'image_url', image_url: { url: u } });
            if (args.which === 'mask') {
                const live = await captureInpaintMask(), rest = live ? [] : (await captureGallery()).slice(1);
                if (!live && !rest.length) throw new Error('Nothing is painted on the inpaint picture and the results hold no mask, so there is no selection to look at. Say so; do not guess what a mask covers.');
                (live ? [live] : rest).forEach(add);
                sawMask = true;
                sysMsg('🔍 looking at the mask');
                return (live ? 'The painted selection is attached, drawn over the picture.' : 'The mask pictures of the last run are attached.') + ' Check only whether it covers the right thing. If it does, a bad result is a matter of prompt, denoising or steps.';
            }
            if (args.which === 'gallery') {
                const all = await captureGallery();
                if (!all.length) throw new Error('There are no results on this tab.');
                all.forEach(add);
                sysMsg(`📷 looking at ${all.length} picture(s)`);
                return `${all.length} picture(s) from the results are attached, in order.`;
            }
            const which = args.which === 'source' ? 'source' : 'result', img = await captureImage(which);
            if (!img) throw new Error(`There is no ${which === 'source' ? 'input picture' : 'result'} on this tab.`);
            lastSeen[seenKey(which)] = hashStr(img);
            add(img);
            sysMsg(`📷 looking at the ${which === 'source' ? 'input picture' : 'result'}`);
            return `The ${which === 'source' ? 'input picture' : 'newest result'} is attached.`;
        }
        case 'lock_detection':
            detectionLocked = true;
            sysMsg('🔒 detection locked');
            return 'The detection settings are protected again.';
        case 'unlock_detection':
            if (!sawMask) throw new Error('You have not looked at the mask, so you cannot know it is wrong. Call get_image with "mask" first. A badly drawn area is a matter of prompt, denoising or steps, not of the mask.');
            detectionLocked = false;
            sawMask = false;   // a fresh look is needed next time
            sysMsg('🔓 detection unlocked');
            return 'The detection settings can be changed now. Make the smallest correction (mostly Mask Expand), then lock_detection.';
        case 'verdict': {
            const e = run(args.gen), v = String(args.verdict || '').toLowerCase();
            if (!['better', 'worse', 'mixed'].includes(v)) throw new Error('The verdict must be better, worse or mixed.');
            e.verdict = v;
            e.note = String(args.note || '').slice(0, 150);
            persistRuns();
            sysMsg(`⚖ run ${e.n}: ${v}${e.note ? ', ' + e.note : ''}`);
            if (args.best === undefined || args.best === null) return 'Noted.';
            const b = run(args.best);
            if (!b.img) throw new Error(`Noted, but the picture of run ${b.n} is gone after a page reload, so it cannot be compared with.`);
            bestResult = { url: b.img, gen: b.n, user: true };
            sysMsg(`⭐ run ${b.n} is the best so far`);
            return `Noted. Run ${b.n} is now what later runs are compared with.`;
        }
        case 'get_settings': {
            const e = run(args.gen), usual = Object.entries(e.snap).filter(([k]) => !LORA_EDITOR.test(k));
            return `Settings of run ${e.n} (${e.tab}):\n` + usual.map(([k, v]) => `${k} = ${v}`).join('\n').slice(0, 6000);
        }
        case 'remember': {
            const note = String(args.note || '').trim();
            if (!note) throw new Error('The note is empty.');
            const r = await apiJSON('/forge-ai/memory', { note, checkpoint: topBarValue('Checkpoint') || '', tab: currentTabName() });
            if (!r.ok) throw new Error('The note could not be saved: ' + (r.error || 'unknown reason'));
            sysMsg('📝 remembered: ' + note);
            await refreshMemory();
            return 'Saved for later chats.';
        }
        case 'revert': {
            const err = await revertTo(args.to);
            if (err) throw new Error(err);
            return `The settings of ${args.to ? 'run ' + args.to : 'the run before'} are back.`;
        }
        case 'switch_tab': {
            const err = await switchTab(args.tab, args.subtab);
            if (err) throw new Error(err);
            await sleep(300);
            const where = args.tab + (args.subtab ? ' → ' + args.subtab : '');
            sysMsg('📑 opened ' + where);
            return `"${where}" is open. SETTINGS lists what is on it.`;
        }
        case 'click': {
            const want = String(args.label || '').trim().toLowerCase();
            if (!want) throw new Error('No button was named.');
            const btns = [...gradioApp().querySelectorAll('button')].filter(b => visible(b) && !b.closest('#fai-panel'));
            const words = b => b.textContent.trim().toLowerCase(), tip = b => (b.title || b.getAttribute('aria-label') || '').trim().toLowerCase();
            const hit = btns.find(b => words(b) === want) || btns.find(b => tip(b) === want) || btns.find(b => words(b).includes(want) || tip(b).includes(want));
            if (!hit) throw new Error(`There is no button "${args.label}" on screen.`);
            if (hit === findGenerateButton()) throw new Error('Use the generate tool for that, so you get to see the picture.');
            hit.click();
            await sleep(400);
            sysMsg(`🖱 pressed "${args.label}"`);
            return `"${args.label}" was pressed.`;
        }
        }
        throw new Error(`There is no tool called "${name}".`);
    }

    /** Carry out the calls of one turn in order: [{id, text, failed}], and the pictures they brought. */
    async function executeTools(calls) {
        const results = [], images = [];
        for (const c of calls) {
            let text, failed = false;
            if (stopRequested) {
                text = 'Not done: the user pressed stop.';
                failed = true;
            } else {
                try {
                    if (c.broken) throw new Error('The arguments could not be read. Send the call again.');
                    text = await runTool(c.name, c.args, images);
                } catch (e) {
                    text = 'Error: ' + e.message;
                    failed = true;
                }
            }
            results.push({ id: c.id, text, failed });
        }
        return { results, images };
    }

    // Cap images sent to the LLM — each costs 1000+ tokens, and if the prompt
    // ever gets truncated server-side, orphaned images crash llama.cpp
    // ("bitmaps does not match markers"). The ORIGINAL source image is always
    // kept so the AI can compare the starting point against the progression;
    // beyond that, the newest images win. Middle ones become placeholders.
    const MAX_IMAGES_SENT = 6;

    function messagesForSend() {
        // locate the very first image in history (the original source)
        let firstImg = null;
        outer:
        for (let i = 0; i < messages.length; i++) {
            const c = messages[i].content;
            if (!Array.isArray(c)) continue;
            for (let j = 0; j < c.length; j++) {
                if (c[j].type === 'image_url') { firstImg = i + ':' + j; break outer; }
            }
        }

        let kept = 0;
        const out = [];
        for (let i = messages.length - 1; i >= 0; i--) {
            const m = messages[i];
            if (!Array.isArray(m.content)) { out.unshift(m); continue; }
            const parts = m.content.map((p, j) => {
                if (p.type !== 'image_url') return p;
                const isOriginal = (i + ':' + j) === firstImg;
                const isReference = referenceImage && p.image_url && p.image_url.url === referenceImage;
                kept++;
                if (isOriginal || isReference || kept <= MAX_IMAGES_SENT - 1) return p;
                return { type: 'text', text: '[an older intermediate image was here — removed to save context]' };
            });
            out.unshift({ ...m, content: parts });
        }
        return out;
    }

    // Persist the (image-pruned) chat so a page reload doesn't lose the
    // conversation — restored in buildUI.
    function persistChat() {
        try { sessionStorage.setItem('fai_chat', JSON.stringify(messagesForSend())); } catch (e) { /* quota — skip */ }
        botAutosave();
    }

    // The bot's own persistent state: survives Forge/browser restarts, cleared
    // ONLY by the 🗑 button. Separate from the ↺ settings snapshot on purpose.
    let botSaveTimer = null;
    function botAutosave() {
        clearTimeout(botSaveTimer);
        botSaveTimer = setTimeout(async () => {
            // serializing the chat (with images) costs several MB of JSON —
            // don't do it repeatedly mid-turn; wait until the agent is idle
            if (busy) { botAutosave(); return; }
            try {
                // run-log images only for the newest 3 runs — keeps the file small
                const runs = settingsHistory.map((r, i) => {
                    const copy = Object.assign({}, r);
                    if (i < settingsHistory.length - 3) delete copy.img;
                    return copy;
                });
                await apiJSON('/forge-ai/botstate/save', {
                    v: 1, ts: Date.now(),
                    messages: messagesForSend(),
                    settingsHistory: runs,
                    genCounter: genCounter,
                    bestResult: bestResult,
                    referenceImage: referenceImage,
                    detectionLocked: detectionLocked,
                    sawMask: sawMask,
                }, 60000);
            } catch (e) { /* best-effort */ }
        }, 3000);
    }

    // Silently bring the bot's memory back on page load (no LLM start, no
    // auto-send) — used when per-tab sessionStorage has nothing (new browser).
    async function botRestoreLatest() {
        try {
            const r = await apiJSON('/forge-ai/botstate/latest', undefined, 60000);
            if (!r || !r.exists || !r.state) return false;
            const s = r.state;
            messages = Array.isArray(s.messages) ? s.messages : [];
            settingsHistory.length = 0;
            settingsHistory.push(...(Array.isArray(s.settingsHistory) ? s.settingsHistory : []));
            genCounter = s.genCounter || 0;
            bestResult = s.bestResult || null;
            referenceImage = s.referenceImage || null;
            detectionLocked = s.detectionLocked !== false;
            sawMask = !!s.sawMask;
            sentImageUrls = new Set();   // a fresh server has nothing cached yet
            for (const m of messages) {
                const text = Array.isArray(m.content)
                    ? m.content.filter(p => p.type === 'text').map(p => p.text).join(' ')
                    : String(m.content || '');
                if (!text || m.auto || m.role === 'tool') continue;
                if (m.role === 'assistant') renderAssistant(text);
                else renderUser(text.length > 400 ? text.slice(0, 400) + '…' : text, 0, false);
            }
            if (messages.length) sysMsg('(bot memory restored from ' + (s.ts ? new Date(s.ts).toLocaleString() : 'last session') + ' — 🗑 clears it for a fresh start)');
            return messages.length > 0;
        } catch (e) {
            return false;
        }
    }

    let stopRequested = false;   // set by the ⏹ send-button while busy
    const MAX_ROUNDS = 40;

    /** Ask the model, and get it going again when it is away. Returns null when that did not work. */
    async function askModel(makePayload, label) {
        for (let attempt = 1; !stopRequested; attempt++) {
            let problem;
            try {
                setActivity(attempt === 1 ? label : `🔄 trying again (${attempt})…`);
                const r = await apiJSON('/forge-ai/chat', makePayload(), 900000);
                if (!r.error) return r;
                problem = r;
            } catch (e) {
                problem = { error: e.message };
            }
            if (problem.too_long && trimHistory(true)) {
                sysMsg('The chat got too long for the model, so its oldest part was dropped.');
                continue;
            }
            if (problem.final) {
                sysMsg('⚠ ' + problem.error);
                return null;
            }
            if (attempt === 1) sysMsg('Chat hiccup (' + problem.error + '), getting the model back…');
            let up = false;
            try { const s = await apiJSON('/forge-ai/status'); up = !!(s.textgen_api_ready && s.model_loaded && !s.sleeping); } catch (e) { /* unreachable */ }
            // a cloud provider has no local server to restart
            if (!up && provider === 'local') {
                setActivity('🔄 restarting the model…');
                try { await startLLM(); } catch (e) { /* keep trying */ }
                await waitForLLM(300000);
            }
            await sleep(Math.min(2000 * attempt, 8000));
            if (attempt >= 6) {
                sysMsg('⚠ The model cannot be reached. Press ⏻ to restart it, or restart Forge. The chat is kept; send a message to try again.');
                return null;
            }
        }
        return null;
    }

    const CLAIMS_CHANGE = /\b(is|are) now\b|\b(set|changed|updated|switched|restored|reset|back|lowered|raised|reduced|increased)( back)? to\b|^done\b|\bi(['’]ve| have) (set|changed|updated|switched|added|removed|turned)\b/i;

    async function agentTurn() {
        let empty = 0, lastCalls = '', same = 0, acted = false, nudge = '';
        for (let round = 0; round < MAX_ROUNDS; round++) {
            // a message sent meanwhile steers the work at once
            if (!stopRequested) await drainQueueLive();
            if (stopRequested) { sysMsg('⏹ stopped by you.'); return; }
            trimHistory();
            // The part that never changes, the conversation, then the live state:
            // only the last is read again when a setting changes.
            const payload = () => ({
                messages: [{ role: 'system', content: systemPrompt() }, ...messagesForSend(), { role: 'user', content: liveContext(allControls()) + nudge }],
                tools: TOOLS,
            });
            // Pictures sent before are still in the model's memory; only new ones take time.
            const urls = new Set(payload().messages.flatMap(m => Array.isArray(m.content) ? m.content.filter(p => p.type === 'image_url').map(p => p.image_url.url) : []));
            const fresh = [...urls].filter(u => !sentImageUrls.has(u)).length;
            const resp = await askModel(payload, fresh ? `👁 looking at ${fresh} new picture${fresh > 1 ? 's' : ''}…` : '🧠 thinking…');
            setActivity('');
            if (stopRequested) { sysMsg('⏹ stopped by you.'); return; }
            if (!resp) return;
            sentImageUrls = urls;

            // some models write their thinking into the reply itself
            let reply = resp.reply || '', think = resp.reasoning || '';
            const inline = /<think>([\s\S]*?)(<\/think>|$)/i.exec(reply);
            if (inline) {
                think = think || inline[1];
                reply = reply.replace(inline[0], '');
            }
            reply = reply.trim();
            if (think.trim()) renderThinking(think.trim());

            const native = (resp.tool_calls || []).map((c, i) => {
                let args = null;
                try { args = JSON.parse(c.function.arguments || '{}'); } catch (e) { /* told to the model */ }
                return { id: c.id || `call_${Date.now()}_${i}`, name: c.function.name, args: args || {}, broken: !args };
            });
            // a model (or person) without tool calls writes them as JSON in the text
            const calls = native.length ? native : extractTools(reply).map(({ tool, ...args }) => ({ name: tool, args }));
            if (!reply && !calls.length) {
                if (++empty > 1) { sysMsg('The model gave no answer. Try saying it differently.'); return; }
                continue;
            }
            // A small model sometimes says a setting is changed without changing it.
            if (!calls.length && !acted && !nudge && CLAIMS_CHANGE.test(reply)) {
                nudge = `\n[CHECK] You were about to say "${reply.slice(0, 200)}", but nothing was changed for this message. If it asks for a change, make it now with the tools. If not, answer without saying that something was changed.`;
                continue;
            }
            acted = acted || calls.length > 0;
            const said = { role: 'assistant', content: reply };
            if (native.length) said.tool_calls = native.map(c => ({ id: c.id, type: 'function', function: { name: c.name, arguments: JSON.stringify(c.args) } }));
            messages.push(said);
            persistChat();
            renderAssistant(reply);
            if (!calls.length) {
                if (resp.finish_reason === 'length') sysMsg('⚠ The answer reached the length limit (Settings → AI Assistant → Max tokens).');
                return;
            }

            const now = JSON.stringify(calls.map(c => [c.name, c.args]));
            same = now === lastCalls ? same + 1 : 0;
            lastCalls = now;

            setActivity('⚙ working…');
            const { results, images } = await executeTools(calls);
            setActivity('');
            if (native.length) messages.push(...results.map(r => ({ role: 'tool', tool_call_id: r.id, content: r.text, ...(r.failed ? { is_error: true } : {}) })));
            const parts = native.length ? [] : [{ type: 'text', text: '[tool results]\n' + results.map(r => r.text).join('\n') }];
            if (images.length) parts.push({ type: 'text', text: '[the picture' + (images.length > 1 ? 's' : '') + ' from your tool call]' }, ...images);
            if (parts.length) messages.push({ role: 'user', content: parts, auto: true });
            persistChat();
            if (same >= 2) { sysMsg('⏸ The assistant keeps trying the same thing, so I stopped it. Tell it what to do instead.'); return; }
        }
        sysMsg('⏸ That was a lot of steps for one message. Send another to go on.');
    }

    /** Drop the oldest exchanges when the chat outgrows the model, never cutting one in half. */
    function trimHistory(hard) {
        const size = m => (typeof m.content === 'string' ? m.content.length : (m.content || []).reduce((n, p) => n + (p.text ? p.text.length : 0), 0))
            + (m.tool_calls ? JSON.stringify(m.tool_calls).length : 0);
        let total = messages.reduce((n, m) => n + size(m), 0);
        if (!hard && total < 90000) return false;
        const goal = Math.min(total, 90000) / 2, starts = messages.map((m, i) => m.role === 'user' && !m.auto ? i : -1).filter(i => i > 0);
        let cut = 0;
        for (const i of starts) {
            if (total <= goal) break;
            total -= messages.slice(cut, i).reduce((n, m) => n + size(m), 0);
            cut = i;
        }
        messages = messages.slice(cut);
        return cut > 0;
    }

    // ------------------------------------------------------------- UI

    let panel, msgsEl, inputEl, statusDot, vramEl, startBtn, stopBtn, attachPreview, activityEl, sendBtnEl, queueEl, providerBtn;
    let queuePaused = false;   // set when auto-start fails or user hits ⏹ — next send resumes

    // Permanent state bar. Steady state (running/off/parked/generating) is
    // always shown; transient activity (thinking, booting, applying) overrides
    // it with a pulsing style while in progress.
    let transientActivity = '';
    let steadyState = '⚪ LLM off';

    function renderActivity() {
        if (!activityEl) return;
        activityEl.textContent = transientActivity || steadyState;
        activityEl.classList.toggle('fai-active', !!transientActivity);
    }

    function setActivity(text) {
        transientActivity = text || '';
        renderActivity();
    }

    function setSteady(text) {
        steadyState = text;
        renderActivity();
    }

    // model selection moved to Settings → AI Assistant (forge_ai_model); the
    // backend uses that default whenever no model is passed
    function currentModel() { return null; }

    function el(tag, cls, text) {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined) e.textContent = text;
        return e;
    }

    function sysMsg(text) {
        const d = el('div', 'fai-msg fai-sys', text);
        msgsEl.appendChild(d);
        msgsEl.scrollTop = msgsEl.scrollHeight;
    }

    function renderThinking(text) {
        const d = el('details', 'fai-msg fai-think');
        d.append(el('summary', null, '🧠 what it was thinking'), el('div', null, text));
        msgsEl.appendChild(d);
        msgsEl.scrollTop = msgsEl.scrollHeight;
    }

    function renderAssistant(text) {
        // hide tool blocks (they show as ⚙ lines when executed) but keep any
        // non-tool code blocks visible so nothing disappears silently
        const clean = text.replace(/```\w*\s*([\s\S]*?)```/g,
            (full, inner) => /"tool"\s*:/.test(inner) ? '' : full).trim();
        if (!clean) return;
        const d = el('div', 'fai-msg fai-assistant', clean);
        msgsEl.appendChild(d);
        msgsEl.scrollTop = msgsEl.scrollHeight;
    }

    function renderUser(text, nImages, queued) {
        const d = el('div', 'fai-msg fai-user' + (queued ? ' fai-queued' : ''),
            text + (nImages ? `  [${nImages} image${nImages > 1 ? 's' : ''}]` : ''));
        // queued messages wait in their own strip at the bottom; they move
        // into the conversation the moment the agent consumes them
        ((queued && queueEl) ? queueEl : msgsEl).appendChild(d);
        msgsEl.scrollTop = msgsEl.scrollHeight;
        return d;
    }

    // Messages queue while the assistant is mid-revision and are processed in
    // order once it frees up (including after a VRAM-juggle LLM restart).
    const sendQueue = [];

    // Queued-but-not-yet-processed messages survive a page reload too — without
    // this, the FIRST message of a session (queued while the LLM cold-boots)
    // vanished if the page was refreshed before the turn started.
    function persistQueue() {
        try { sessionStorage.setItem('fai_queue', JSON.stringify(sendQueue.map(it => it.text))); } catch (e) { /* quota — skip */ }
    }

    function onSend() {
        const text = inputEl.value.trim();
        if (!text) return;
        inputEl.value = '';
        inputEl.style.height = '';   // collapse the auto-grown box back to 2 rows
        queuePaused = false;   // a new send always resumes the queue
        const item = { text, images: pendingImages.slice() };
        pendingImages = [];
        attachPreview.textContent = '';
        item.bubble = renderUser(text, item.images.length, busy || sendQueue.length > 0);
        sendQueue.push(item);
        persistQueue();
        processQueue();
    }

    // If the LLM stack isn't up, bring it up (unload Forge weights, boot or
    // wake it) so the user can just type without pressing ⏻.
    async function ensureLLM() {
        try {
            const s = await apiJSON('/forge-ai/status');
            provider = s.provider || provider;
            if (provider === 'claude' || provider === 'claude_code') {
                if (s.claude_ready) return true;
                // neither provider has a local server to boot: falling through to
                // startLLM() unloaded Forge's checkpoint and spawned llama-server,
                // then waited 5 minutes for a status that could never become ready
                sysMsg(provider === 'claude_code' ?
                    '🤝 Claude Code selected but no takeover session is active — ask your Claude Code session to take over the Forge session.' :
                    '☁ Claude selected but no API key found. Set ANTHROPIC_API_KEY or create extensions/forge-ai-assistant/anthropic_key.txt.');
                return false;
            }
            // asleep (a page reload in the middle of a picture) is not ready:
            // starting it below wakes it
            if (s.textgen_api_ready && s.model_loaded && !s.sleeping) return true;
        } catch (e) { /* fall through to start */ }
        if (provider !== 'local') return false;
        sysMsg('Starting the model…');
        try {
            await startLLM();
        } catch (e) {
            sysMsg('The model did not start: ' + e.message);
            return false;
        }
        const ok = await waitForLLM(300000);
        sysMsg(ok ? 'The model is ready.' : 'The model did not start. Forge\'s console window says why.');
        return ok;
    }

    function setBusyUI(on) {
        if (!sendBtnEl) return;
        sendBtnEl.textContent = on ? '⏹' : '➤';
        sendBtnEl.title = on ? 'Stop the assistant (finishes the current step, keeps the chat)' : 'Send';
    }

    // Move one queued message into the live conversation (bubble + content).
    async function consumeQueueItem(item) {
        item.bubble.classList.remove('fai-queued');
        if (queueEl && item.bubble.parentElement === queueEl) msgsEl.appendChild(item.bubble);
        msgsEl.scrollTop = msgsEl.scrollHeight;
        const autoParts = autoSee ? await autoImageParts() : [];
        const nImages = item.images.length + autoParts.filter(p => p.type === 'image_url').length;
        let content;
        if (nImages) {
            content = [{ type: 'text', text: item.text }];
            item.images.forEach(u => content.push({ type: 'image_url', image_url: { url: u } }));
            content.push(...autoParts);
        } else {
            content = item.text;
        }
        messages.push({ role: 'user', content: content });
        persistChat();
        persistQueue();   // it's in the chat now — drop it from the pending set
    }

    // Called each round of the chase loop so a message sent mid-run steers the
    // chase live instead of sitting stuck behind the never-ending turn.
    async function drainQueueLive() {
        let drained = 0;
        while (sendQueue.length && !stopRequested) {
            await consumeQueueItem(sendQueue.shift());
            turnRuns = 0; emptyPromptSaid = false;
            drained++;
        }
        if (drained) sysMsg('↪ folding in your message…');
        return drained;
    }

    async function processQueue() {
        if (busy) return;   // the running loop below will pick up new items
        busy = true;
        stopRequested = false;
        setBusyUI(true);
        try {
            while (sendQueue.length && !stopRequested) {
                while (restoring) await sleep(1000);   // LLM coming back up — wait
                if (!(await ensureLLM())) {
                    queuePaused = true;
                    sysMsg('⏸ your message is held in the queue — the model could not start. Forge\'s console window says why; press Enter to try again.');
                    break;
                }
                await consumeQueueItem(sendQueue.shift());
                turnRuns = 0; emptyPromptSaid = false;
                try {
                    await agentTurn();
                } catch (e) {
                    sysMsg('⚠ Something went wrong mid-turn: ' + e.message + ' — your chat history is intact, send another message to continue.');
                }
            }
        } finally {
            busy = false;
            stopRequested = false;
            setBusyUI(false);
            setActivity('');
        }
    }

    async function onAttach(which) {
        const img = await captureImage(which);
        if (!img) { sysMsg('No ' + which + ' image found on this tab.'); return; }
        pendingImages.push(img);
        attachPreview.textContent = pendingImages.length + ' image(s) attached to next message';
    }

    async function onStart() {
        startBtn.disabled = true;
        try {
            sysMsg('Making room on the graphics card and starting the model…');
            await startLLM();
            const ok = await waitForLLM(300000);
            sysMsg(ok ? 'The model is ready. Forge loads its own again by itself when you generate.'
                      : 'The model did not answer in time. Forge\'s console window says why.');
        } catch (e) {
            sysMsg('Start failed: ' + e.message);
        } finally {
            startBtn.disabled = false;
        }
    }

    async function onStop() {
        try {
            await apiJSON('/forge-ai/textgen/stop', { mode: 'kill' }, 90000);
            sysMsg('LLM fully shut down — VRAM and RAM freed.');
        } catch (e) {
            sysMsg('Stop failed: ' + e.message);
        }
    }

    async function refreshStatus() {
        try {
            const s = await apiJSON('/forge-ai/status');
            provider = s.provider || provider;
            if (providerBtn && providerBtn.value !== provider) providerBtn.value = provider;
            if (provider === 'claude_code' || provider === 'claude') {
                const label = provider === 'claude_code' ? 'Claude Code' : 'Claude API';
                statusDot.className = 'fai-dot ' + (s.claude_ready ? 'fai-on' : 'fai-off');
                statusDot.title = s.claude_ready ? (label + ' ready') : (label + ' selected — not connected');
                if (s.vram) vramEl.textContent = `${label} · Forge VRAM ${s.vram.free_gb}/${s.vram.total_gb} GB free`;
                return;
            }
            const ready = s.textgen_api_ready && s.model_loaded;
            const mid = !ready && (s.textgen_proc || s.textgen_api_ready);
            statusDot.className = 'fai-dot ' + (ready ? 'fai-on' : (mid ? 'fai-mid' : 'fai-off'));
            statusDot.title = s.sleeping ? 'LLM hibernated — VRAM free, wakes in ~1.5s'
                : (ready ? 'LLM ready'
                    : (s.textgen_api_ready ? 'server warm, model unloaded (fast start)'
                        : (s.textgen_proc ? 'llama-server starting…' : 'LLM off')));
            if (s.vram) vramEl.textContent = `VRAM ${s.vram.free_gb} / ${s.vram.total_gb} GB free`;
        } catch (e) { /* ignore */ }
    }

    function buildUI() {
        const fab = el('div', null, '🤖');
        fab.id = 'fai-fab';
        fab.title = 'AI Assistant';

        panel = el('div');
        panel.id = 'fai-panel';
        panel.style.display = 'none';

        const header = el('div', 'fai-header');
        statusDot = el('span', 'fai-dot fai-off');
        startBtn = el('button', 'fai-btn', '⏻ Start LLM');
        stopBtn = el('button', 'fai-btn', '⏹ Stop');
        stopBtn.title = 'Shut the model down and free its memory. Making room for a picture happens by itself.';
        const eyeBtn = el('button', 'fai-btn fai-eye-on', '👁');
        eyeBtn.title = 'Auto-attach source & result images (on)';
        const bestBtn = el('button', 'fai-btn', '⭐');
        bestBtn.title = 'Mark the current result as the best — future judging compares against it';
        bestBtn.onclick = async () => {
            let img = null;
            try { img = await captureImage('result'); } catch (e) { /* none */ }
            if (!img) { sysMsg('No current result to mark as best.'); return; }
            const lastGen = settingsHistory.length ? settingsHistory[settingsHistory.length - 1] : null;
            const gen = lastGen ? lastGen.n : (genCounter || 1);
            bestResult = { url: img, gen: gen, user: true };
            if (lastGen) { lastGen.verdict = 'better'; lastGen.note = 'user marked as best'; lastGen.img = img; persistRuns(); }
            sysMsg(`⭐ marked generation #${gen} as the best — judging now compares against it`);
            // tell the running assistant so it stops arguing for the old best
            if (busy || sendQueue.length) {
                sendQueue.push({ text: `Run ${gen} is the best one so far. Work from that one.`, images: [], bubble: renderUser(`⭐ set #${gen} as best`, 0, true) });
                persistQueue();
            }
        };
        providerBtn = document.createElement('select');
        providerBtn.className = 'fai-provider';
        providerBtn.title = 'AI driver mode';
        [['local', '🧠 Local'], ['claude_code', '🤝 Claude Code'], ['claude', '☁ Claude API']].forEach(([v, t]) => {
            const o = document.createElement('option');
            o.value = v; o.textContent = t;
            providerBtn.appendChild(o);
        });
        const clearBtn = el('button', 'fai-btn', '🗑');
        clearBtn.title = 'Clear chat';
        const closeBtn = el('button', 'fai-btn', '✕');
        header.append(statusDot, providerBtn, startBtn, stopBtn, bestBtn, eyeBtn, clearBtn, closeBtn);
        providerBtn.onchange = async () => {
            const next = providerBtn.value;
            try {
                const r = await apiJSON('/forge-ai/provider', { provider: next });
                provider = r.provider;
                if (provider === 'claude_code') {
                    sysMsg(r.claude_ready
                        ? '🤝 Switched to Claude Code — your Claude Code session is driving. No VRAM juggle; Forge keeps its model.'
                        : '🤝 Claude Code selected, but no takeover session is active yet. In your Claude Code session, tell it to take over the Forge session.');
                } else if (provider === 'claude') {
                    sysMsg(r.claude_ready ? '☁ Switched to Claude API (cloud, billed to your key). No VRAM juggle.'
                        : '☁ Claude API selected but no key found — set ANTHROPIC_API_KEY or anthropic_key.txt.');
                } else {
                    sysMsg('🧠 Switched to Local (Qwen). VRAM juggle re-enabled.');
                }
                refreshStatus();
            } catch (e) { sysMsg('Provider switch failed: ' + e.message); }
        };
        eyeBtn.onclick = () => {
            autoSee = !autoSee;
            eyeBtn.className = 'fai-btn' + (autoSee ? ' fai-eye-on' : '');
            eyeBtn.title = 'Auto-attach source & result images (' + (autoSee ? 'on' : 'off') + ')';
        };
        eyeBtn.onclick = () => {
            autoSee = !autoSee;
            eyeBtn.className = 'fai-btn' + (autoSee ? ' fai-eye-on' : '');
            eyeBtn.title = 'Auto-attach source & result images (' + (autoSee ? 'on' : 'off') + ')';
        };

        vramEl = el('div', 'fai-vram', '');
        activityEl = el('div', 'fai-activity', '');
        msgsEl = el('div', 'fai-msgs');
        queueEl = el('div', 'fai-queue');
        attachPreview = el('div', 'fai-attach-preview', '');

        const inputRow = el('div', 'fai-input-row');
        inputEl = document.createElement('textarea');
        inputEl.className = 'fai-input';
        inputEl.placeholder = 'e.g. "the inpainted face looks mushy, help me fix it"';
        inputEl.rows = 2;
        // grow with the text (up to the CSS max-height) so long messages stay visible
        inputEl.addEventListener('input', () => {
            inputEl.style.height = 'auto';
            inputEl.style.height = Math.min(inputEl.scrollHeight + 2, 180) + 'px';
        });
        const attachRes = el('button', 'fai-btn', '📷');
        attachRes.title = 'Attach latest result image';
        const attachSrc = el('button', 'fai-btn', '🖼');
        attachSrc.title = 'Attach source/inpaint image';
        const refBtn = el('button', 'fai-btn', '📎');
        refBtn.title = 'Upload a reference image for the AI to match/use as a target';
        const refInput = document.createElement('input');
        refInput.type = 'file';
        refInput.accept = 'image/*';
        refInput.style.display = 'none';
        refBtn.onclick = () => refInput.click();
        refInput.onchange = () => {
            const f = refInput.files && refInput.files[0];
            if (!f) return;
            const reader = new FileReader();
            reader.onload = async () => {
                let url = String(reader.result);
                // reference is the TARGET to match precisely — feed it at high
                // resolution/quality so the model sees the details it must copy.
                try { url = await shrinkDataUrl(url, 1568, 0.92); } catch (e) { /* use original */ }
                referenceImage = url;
                sysMsg('📎 reference image uploaded (high-res) — the AI will use it as a target');
                // hand it to the assistant right away as a pinned reference
                messages.push({ role: 'user', content: [
                    { type: 'text', text: '[REFERENCE IMAGE from the user, to match in whatever they ask for]' },
                    { type: 'image_url', image_url: { url: url } },
                ] });
                persistChat();
                renderUser('📎 reference image', 1, false);
            };
            reader.readAsDataURL(f);
            refInput.value = '';
        };
        sendBtnEl = el('button', 'fai-btn fai-send', '➤');
        inputRow.append(inputEl, refInput, refBtn, attachSrc, attachRes, sendBtnEl);

        panel.append(header, vramEl, activityEl, msgsEl, queueEl, attachPreview, inputRow);
        renderActivity();
        document.body.append(fab, panel);

        fab.onclick = () => {
            const show = panel.style.display === 'none';
            panel.style.display = show ? 'flex' : 'none';
            if (show) {
                panelEverOpened = true;   // watchdog switches to its 3s cadence
                refreshStatus();
                if (!statusTimer) statusTimer = setInterval(refreshStatus, 5000);
            } else if (statusTimer) {
                clearInterval(statusTimer); statusTimer = null;
            }
        };
        closeBtn.onclick = () => fab.onclick();
        startBtn.onclick = onStart;
        stopBtn.onclick = onStop;
        clearBtn.onclick = () => {
            messages = [];
            msgsEl.innerHTML = '';
            lastSeen = {};
            genCounter = 0;
            settingsHistory.length = 0;
            bestResult = null;
            detectionLocked = true;
            sawMask = false;
            referenceImage = null;
            sentImageUrls = new Set();
            try { sessionStorage.removeItem('fai_chat'); sessionStorage.removeItem('fai_runs'); sessionStorage.removeItem('fai_queue'); } catch (e) { }
            clearTimeout(botSaveTimer);   // cancel any pending autosave that would resurrect it
            apiJSON('/forge-ai/botstate/clear', {}).then(() => sysMsg('🗑 bot memory cleared — fresh start.')).catch(() => { });
        };
        sendBtnEl.onclick = () => {
            if (busy) {
                stopRequested = true;
                queuePaused = true;   // don't auto-resume queued messages after a manual stop
                sysMsg('⏹ stop requested — finishing the current step…');
            } else {
                onSend();
            }
        };
        attachRes.onclick = () => onAttach('result');
        attachSrc.onclick = () => onAttach('source');
        inputEl.addEventListener('keydown', e => {
            if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); onSend(); }
        });

        apiJSON('/sdapi/v1/options').then(o => { forgePreset = o.forge_preset || null; }).catch(() => { });
        refreshMemory();
        refreshGuidance();

        sysMsg('Hi! Ask me something, tell me what to set, or say what picture you want. I see the settings on the open tab, your input picture and your newest result (👁 turns the pictures off). I only make a picture when you ask for one.');

        // restore the run log from before a page reload
        try {
            const runs = JSON.parse(sessionStorage.getItem('fai_runs') || 'null');
            if (runs && Array.isArray(runs.settingsHistory)) {
                genCounter = runs.genCounter || 0;
                settingsHistory.length = 0;
                settingsHistory.push(...runs.settingsHistory);
            }
        } catch (e) { /* start fresh */ }

        // restore chat: same-tab reload first (freshest), otherwise the bot's
        // own saved state from the server (survives browser/Forge restarts,
        // cleared only by 🗑)
        let restoredFromTab = false;
        try {
            const saved = JSON.parse(sessionStorage.getItem('fai_chat') || 'null');
            if (Array.isArray(saved) && saved.length) {
                messages = saved;
                for (const m of saved) {
                    const text = Array.isArray(m.content)
                        ? m.content.filter(p => p.type === 'text').map(p => p.text).join(' ')
                        : String(m.content || '');
                    if (!text || m.auto || m.role === 'tool') continue;
                    if (m.role === 'assistant') renderAssistant(text);
                    else renderUser(text.length > 400 ? text.slice(0, 400) + '…' : text, 0, false);
                }
                restoredFromTab = true;
                sysMsg('(chat restored after page reload)');
            }
        } catch (e) { /* corrupt save — start fresh */ }
        if (!restoredFromTab) botRestoreLatest();

        // restore messages that were still queued (never made it into the chat)
        // when the page reloaded — e.g. the first question of a session sent
        // while the LLM was cold-booting. Re-queue and process them.
        try {
            const pending = JSON.parse(sessionStorage.getItem('fai_queue') || 'null');
            if (Array.isArray(pending) && pending.length) {
                for (const text of pending) {
                    const item = { text, images: [] };
                    item.bubble = renderUser(text.length > 400 ? text.slice(0, 400) + '…' : text, 0, true);
                    sendQueue.push(item);
                }
                sysMsg(`(restored ${pending.length} unsent message${pending.length > 1 ? 's' : ''} from before the reload — sending…)`);
                setTimeout(() => processQueue(), 1500);
            }
        } catch (e) { /* corrupt save — start fresh */ }

        // Worker-paced so it keeps running when the tab is unfocused. The
        // cadence adapts: a 3s beat is only worth its cost while the assistant
        // is actually in use. Idle -- panel never opened, nothing generating --
        // it ran ~1 request/second FOREVER (status + progress + guidance), and
        // with llama-server down each /forge-ai/status could block a server
        // thread for seconds while its probes timed out. Back off to 20s when
        // there is nothing to watch.
        (async () => {
            for (;;) {
                var active = panelEverOpened || busy;
                await sleep(active ? 3000 : 20000);
                // a closed panel with nothing going on costs nothing
                if (!busy && panel.style.display === 'none') continue;
                try { await watchdog(); } catch (e) { /* keep ticking */ }
            }
        })();
    }

    onUiLoaded(buildUI);
})();
