/* Generating: progress, live preview, pausing, repeating, and picking a run up
 * again after the page was reloaded. */
"use strict";

F.title = document.title;
const runs = new Map();             // task id -> progress display
let begun = null;                   // the buttons that turned into Interrupt / Skip last

/** Show which of Generate / Interrupt / Skip a tab offers. */
F.busy = function(tab, state) {
    const b = document.getElementById(tab + "_generate_box");
    if (!b) return;
    if (state === "busy" && b.dataset.state !== "paused") begun = tab;
    b.dataset.state = state;
    const left = document.getElementById(tab + "_interrupt"), right = document.getElementById(tab + "_skip");
    const paused = state === "paused";
    if (left) left.textContent = paused ? "\u2715 Cancel" : F.comp(tab + "_interrupt").value;
    if (right) right.textContent = paused ? "\u25b6 Resume" : F.comp(tab + "_skip").value;
};

const clock = s => {
    s = Math.round(s);
    const p = n => String(n).padStart(2, "0");
    return s >= 3600 ? `${p(Math.floor(s / 3600))}:${p(Math.floor(s / 60) % 60)}:${p(s % 60)}` : s >= 60 ? `${p(Math.floor(s / 60))}:${p(s % 60)}` : s + "s";
};

/** Follow a task until it ends. Polls only while something is running. */
function requestProgress(task, container, gallery, atEnd, onProgress) {
    const el = x => typeof x === "string" ? document.getElementById(x) : x;
    const box = el(container), g = el(gallery)?.querySelector(".gallery") || null;
    const bar = F.make("div", "progressDiv"), fill = F.make("div", "progress queued", "Sending\u2026");
    bar.append(fill);
    const holder = box?.parentNode;
    if (holder) {
        holder.classList.add("progress-container");
        holder.insertBefore(bar, box);
        bar.hidden = opts.show_progressbar === false;
    }
    const tab = [...document.querySelectorAll(".generate-box")].map(x => x.id.replace("_generate_box", "")).find(t => typeof container === "string" && container.startsWith(t + "_gallery"));
    let over = false, wasActive = false, preview = null, seen = 0, wake = null;
    if (opts.prevent_screen_sleep_during_generation !== false) navigator.wakeLock?.request("screen").then(w => over ? w.release() : wake = w).catch(() => {});

    const end = () => {
        if (over) return;
        over = true;
        runs.delete(task);
        wake?.release().catch(() => {});
        bar.remove();
        preview?.remove();
        document.title = F.title;
        F.guard("end of run", () => atEnd?.());
    };
    const run = {end, tab, box: begun, waiting: false};
    begun = null;
    runs.set(task, run);

    (async() => {
        const started = Date.now();
        while (!over) {
            let r;
            try {
                r = await F.api("/internal/progress", {body: {id_task: task, id_live_preview: seen, live_preview: !!g && !document.hidden}, patience: Infinity, timeout: 20000});
            } catch (e) {
                break;
            }
            if (over) return;
            if (r.completed || wasActive && !r.active && !r.queued) break;
            if (!r.active && !r.queued && Date.now() - started > 40000) break;
            wasActive ||= r.active;
            run.waiting = r.queued && !r.active;
            const info = r.textinfo && !/\n|^Waiting\.\.\.$|^In queue:/i.test(r.textinfo) ? r.textinfo : "";
            const place = /In queue:\s*(\d+)\s*\/\s*(\d+)/i.exec(r.textinfo || "");
            let text;
            if (r.paused) text = "Paused after first preview. Resume or Cancel";
            else if (r.active) text = [info || (r.progress ? "" : "Loading\u2026"), r.progress ? Math.round(r.progress * 100) + "%" : "", r.eta ? "ETA: " + clock(r.eta) : ""].filter(Boolean).join(" ");
            else if (r.queued) text = place ? `Accepted, ${place[1]} of ${place[2]} in queue` : "Accepted, waiting for the GPU\u2026";
            else text = "Sending\u2026";
            fill.classList.toggle("queued", !(r.progress > 0) && !r.paused);
            fill.style.width = r.progress > 0 ? r.progress * 100 + "%" : "100%";
            fill.textContent = text;
            document.title = opts.show_progress_in_title !== false && r.progress > 0 ? `[${text}] ${F.title}` : F.title;
            if (tab) {
                const now = document.getElementById(tab + "_generate_box")?.dataset.state;
                if (r.paused && now !== "paused") F.busy(tab, "paused");
                else if (!r.paused && now === "paused") F.busy(tab, "busy");
            }
            if (r.live_preview && g) {
                seen = r.id_live_preview;
                const img = new Image();
                img.src = r.live_preview;
                await img.decode().catch(() => {});
                if (over) return;
                if (!preview) {
                    g.append(preview = F.make("div", "gprev livePreview"));
                    if (tab) preview.addEventListener("click", () => F.viewPreview(F.comp(tab + "_gallery"), preview.firstChild.src));
                }
                preview.replaceChildren(img);
                const shown = tab && F.comp(tab + "_gallery");
                if (shown) shown.lastPreview = img.src;
                F.onPreview?.(img.src);
            }
            F.guard("progress", () => onProgress?.(r));
            await sleep(Math.max(250, opts.live_preview_refresh_period || 1000));
        }
        // The task is over, but its result may still be on its way.
        for (let i = 0; i < 40 && !over; i++) await sleep(250);
        end();
    })();
}
window.requestProgress = requestProgress;      // Replacer follows its own runs with it
F.taskOn = tab => [...runs].findLast(([, r]) => r.box === tab)?.[0] ?? null;
F.isRunning = tab => [...runs.values()].some(r => !tab || r.tab === tab);

// Resume takes the place of Skip while a run is paused.
document.addEventListener("click", e => {
    const b = e.target.closest?.("button[id$=_skip]");
    if (b?.parentNode.dataset.state !== "paused") return;
    e.preventDefault();
    e.stopImmediatePropagation();
    F.busy(b.id.replace(/_skip$/, ""), "busy");
    F.api("/internal/resume", {method: "POST"}).catch(err => F.toast(err.message, "error"));
}, true);

// ---------------------------------------------------------------- picking up again

const RUN = F.key("run");
F.onRunStarted = function(h, job, data) {
    const task = typeof data[0] === "string" && /^task\(/.test(data[0]) ? data[0] : null;
    const c = F.C.get(job.trigger);
    // Interrupt and Skip name the picture they are about; they are not it
    if (!task || /_(interrupt|interrupting|skip)$/.test(c?.props.elem_id)) return null;
    F.guard("note run", () => sessionStorage.setItem(RUN, JSON.stringify({job: job.job, task, key: c?.key, tab: runs.get(task)?.tab})));
    return () => {
        sessionStorage.removeItem(RUN);
        const run = runs.get(task), box = document.getElementById(run?.box + "_generate_box");
        const cancelled = run?.waiting && box?.dataset.state === "interrupting";
        run?.end();
        F.onRunEnded?.(run?.tab, cancelled);
    };
};
F.pickUpRun = async function() {
    const saved = JSON.parse(sessionStorage.getItem(RUN) || "null");
    if (!saved) return;
    let first;
    try {
        first = await F.api("/fastui/job/" + saved.job + "?wait=0");
    } catch (e) {
        sessionStorage.removeItem(RUN);
        if (e.status === 404) F.toast("The run that was going on ended when Forge restarted.", "warning");
        return;
    }
    if (saved.tab && saved.tab !== "txt2img") await F.openTab("tab_" + saved.tab);
    // Generate starts several handlers: this is the one that fills the gallery.
    const id = F.byKey.get(saved.key), gallery = F.byName.get(saved.tab + "_gallery");
    const h = [...F.H.values()].find(x => x.backend_fn && x.outputs.includes(gallery) && (x.targets || EMPTY).some(t => t[0] === id));
    if (!h) return sessionStorage.removeItem(RUN);
    if (!first.done && saved.tab) {
        F.busy(saved.tab, "busy");
        requestProgress(saved.task, saved.tab + "_gallery_container", saved.tab + "_gallery", () => F.busy(saved.tab, "idle"));
    }
    try {
        await F.follow(first, h);
    } finally {
        sessionStorage.removeItem(RUN);
        runs.get(saved.task)?.end();
    }
};

// ---------------------------------------------------------------- repeating

const forever = new Set();
F.generate = tab => document.getElementById(tab + "_generate")?.click();
F.onRunEnded = function(tab, cancelled) {
    if (!tab) return;
    if (!cancelled) F.chime();
    if (!cancelled && document.hidden && window.Notification?.permission === "granted") F.guard("notify", () => new Notification("Your image is finished."));
    recentRuns();
    if (/^(txt|img)2img$/.test(tab)) F.countTokens(tab);        // it is not counted during a run
    if (F.runAgain === tab) {
        F.runAgain = null;
        soon(() => F.generate(tab));
    } else if (forever.has(tab)) soon(() => forever.has(tab) && F.generate(tab));
};
F.onRunFailed = () => forever.clear();

document.addEventListener("contextmenu", e => {
    const b = e.target.closest?.("#txt2img_generate_box button, #img2img_generate_box button");
    document.getElementById("context-menu")?.remove();
    if (!b) return;
    e.preventDefault();
    const tab = b.id.split("_")[0], menu = F.make("div");
    menu.id = "context-menu";
    const item = (text, act) => {
        const a = F.make("button", "", text);
        a.type = "button";
        a.addEventListener("click", act);
        menu.append(a);
    };
    item("Generate forever", () => {
        forever.add(tab);
        if (!F.isRunning(tab)) F.generate(tab);
    });
    item("Cancel generate forever", () => forever.delete(tab));
    menu.style.left = Math.min(e.pageX, innerWidth - 220) + "px";
    menu.style.top = e.pageY + "px";
    document.body.append(menu);
});
document.addEventListener("click", () => document.getElementById("context-menu")?.remove());

/** Will the server see this file as the browser does? Not if it has a colour
 *  profile that only the browser applies, or more than 8 bits. */
const asIs = new WeakMap();
async function sameColours(file) {
    const head = new TextDecoder("latin1").decode(await file.slice(0, 1 << 18).arrayBuffer());
    if (file.type === "image/jpeg") {
        const profile = head.indexOf("ICC_PROFILE\0");
        return (profile < 0 || /sRGB|s\0R\0G\0B/.test(head.slice(profile, profile + 4000))) && !/\xff[\xc0-\xc2]\0\x14/.test(head);       // the last is CMYK
    }
    if (file.type === "image/png") {
        const start = head.slice(0, head.indexOf("IDAT"));
        return head.charCodeAt(24) === 8 && !/iCCP|cICP/.test(start) && (!start.includes("gAMA") || start.includes("sRGB"));
    }
    return file.type === "image/webp" && !/ICCP|ANIM/.test(head);
}

// The canvas hands its picture over a moment after it is drawn. A run started
// in that moment would use the picture before it, so wait. (Its own script has
// the same guard; this page replaces only how the picture is sent.)
F.canvas = function(args) {
    const uuid = args[0];
    if (!document.getElementById("container_" + uuid) || !window.ForgeCanvas) return;
    const proto = window.ForgeCanvas.prototype;
    if (!proto.fastui) {
        proto.fastui = true;
        // Remember the file a picture came from: a photo is much smaller as it
        // was than drawn again as PNG.
        const {handleFileUpload, uploadBase64} = proto;
        // It also watches its size, which changes once more when it is taken off the page.
        for (const name of ["adjustInitialPositionAndScale", "drawImage"]) {
            const draw = proto[name];
            proto[name] = function() {
                if (document.getElementById("image_" + this.uuid)) return draw.call(this);
            };
        }
        proto.handleFileUpload = function(file) {
            this.nextFile = file;
            if (file) F.guard("read picture", async () => asIs.set(file, await sameColours(file)));
            return handleFileUpload.call(this, file);
        };
        proto.uploadBase64 = function(value) {
            this.sourceFile = String(value).startsWith("data:") ? this.nextFile : null;
            this.nextFile = null;
            const near = this.sourceFile ? value : F.nearest(String(value));
            const out = uploadBase64.call(this, near);
            if (near !== value) this._bgServerValue = value;        // what the server is told stays the file's name
            const img = document.getElementById("image_" + this.uuid), box = document.getElementById("container_" + this.uuid);
            if (img && box) F.arriving(img, box);
            return out;
        };
        proto._forgeUploadCanvasPNG = async function(canvas) {
            const source = canvas === this.temp_canvas ? this.sourceFile : null, photo = source?.type === "image/jpeg";
            const blob = asIs.get(source) ? source : await new Promise(r => photo ? canvas.toBlob(r, "image/jpeg", 1) : canvas.toBlob(r, "image/png"));
            if (!blob) throw new Error("the canvas is empty");
            const file = new File([blob], "forge-canvas." + blob.type.split("/")[1], {type: blob.type});
            const [ref] = await F.upload([file], document.getElementById("container_" + this.uuid), {canCancel: false});
            return ref.path;
        };
    }
    const canvas = new window.ForgeCanvas(...args);
    // A number with arrows beside each brush slider, as the settings sliders have.
    for (const r of document.querySelectorAll(`#toolbar_${CSS.escape(uuid)} .forge-toolbar-range`)) {
        const n = make("input"), wrap = make("span", "numwrap"), label = r.previousElementSibling;
        n.type = "number";
        n.step = 1;
        n.setAttribute("aria-label", label.textContent.trim());
        const show = () => [n.min, n.max, n.value] = [r.min, r.max, r.value];
        const put = v => {
            r.value = Math.round(v) || 0;       // the slider keeps it within its own ends
            show();
            r.dispatchEvent(new Event("input", {bubbles: true}));
        };
        show();
        r.addEventListener("input", show);
        n.addEventListener("change", () => put(+n.value));
        wrap.append(n, arrows(n, put, () => {}));
        r.after(wrap);      // not in the label: the canvas hides that when it is small
    }
    for (const [cls, bind] of [["background", "uploadBase64"], ["foreground", "uploadBase64DrawingCanvas"]]) {
        const t = document.querySelector(`#${CSS.escape(uuid)}.logical_image_${cls} textarea`);
        if (t?.value) F.guard("show canvas picture", () => canvas[bind](t.value.replace(/^forge-file:/, "gradio_api/file=")));
    }
    return canvas;
};
