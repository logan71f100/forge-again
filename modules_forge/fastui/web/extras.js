/* Small things that only matter to those who set them: sizes, sound, gamepad, translations. */

// ---------------------------------------------------------------- sizes from Settings

onOptionsAvailable(applySizes);
onOptionsChanged(applySizes);
function applySizes() {
    const px = v => +v > 0 ? +v + "px" : "";
    const style = document.documentElement.style, width = px(opts.extra_networks_card_width), height = px(opts.extra_networks_card_height);
    style.setProperty("--card-columns", width && `repeat(auto-fill,${width})`);
    style.setProperty("--card-height", height);
    style.setProperty("--card-ratio", height && "auto");
    style.setProperty("--card-text", opts.extra_networks_card_text_scale ?? 1);
    style.setProperty("--viewer-bar", opts.sd_webui_modal_lightbox_toolbar_opacity ?? 0.9);
    style.setProperty("--viewer-icons", opts.sd_webui_modal_lightbox_icon_opacity ?? 1);
    style.setProperty("--gallery-height", CSS.supports("height", opts.gallery_height || "") ? opts.gallery_height : "");
}

// ---------------------------------------------------------------- sound when a run is done

F.chime = function() {
    const file = F.value("audio_notification");
    if (!file) return;
    const sound = new Audio(F.fileUrl(file));
    sound.volume = Math.min(1, Math.max(0, (opts.notification_volume ?? 100) / 100));
    sound.play().catch(() => {});       // the browser decides whether a page may make noise
};

// ---------------------------------------------------------------- what img2img will keep of the picture

let cropTimer = 0;
document.addEventListener("input", e => {
    if (!e.target.closest?.("#img2img_width, #img2img_height")) return;
    const img = [...document.querySelectorAll("#mode_img2img img")].find(i => i.offsetParent && i.naturalWidth);
    const width = F.value("img2img_width"), height = F.value("img2img_height");
    if (!img || !width || !height) return;
    let mark = document.getElementById("crop_mark");
    if (!mark) document.body.append(mark = F.make("div"));
    mark.id = "crop_mark";
    const r = img.getBoundingClientRect(), scale = Math.min(r.width / width, r.height / height), w = width * scale, h = height * scale;
    Object.assign(mark.style, {left: r.left + (r.width - w) / 2 + "px", top: r.top + (r.height - h) / 2 + "px", width: w + "px", height: h + "px"});
    mark.hidden = false;
    clearTimeout(cropTimer);
    cropTimer = setTimeout(() => mark.hidden = true, 1500);
});

// ---------------------------------------------------------------- browsing pictures with a gamepad

let padTimer = 0, padWaits = 0;
const padTurn = by => {
    if (Date.now() < padWaits) return;
    padWaits = Date.now() + (opts.js_modal_lightbox_gamepad_repeat || 250);
    turn(by);
};
addEventListener("gamepadconnected", () => {
    padTimer ||= setInterval(() => {
        if (!view || !opts.js_modal_lightbox_gamepad) return;
        const x = [...navigator.getGamepads()].map(p => p?.axes[0] || 0).find(v => Math.abs(v) >= 0.3);
        if (x) padTurn(Math.sign(x));
        else padWaits = 0;
    }, 30);
});
addEventListener("gamepaddisconnected", () => {
    if ([...navigator.getGamepads()].some(Boolean)) return;
    clearInterval(padTimer);
    padTimer = 0;
});
// the pointer of a VR controller scrolls sideways
addEventListener("wheel", e => {
    if (view && opts.js_modal_lightbox_gamepad && Math.abs(e.deltaX) >= 0.6) padTurn(Math.sign(e.deltaX));
});

// ---------------------------------------------------------------- translations

/** Show the page in the language chosen in Settings. Only what is drawn changes:
 *  names and values stay what the server knows. */
F.translate = function(words) {
    if (!words || !Object.keys(words).length) return;
    localization = words;
    const ours = new WeakMap();
    const skip = "script,style,textarea,.infotext,.model_selection .dd-btn,.card";
    const text = node => {
        const old = node.data.trim(), now = words[old];
        if (!now || ours.get(node) === node.data || node.parentElement?.closest(skip)) return;
        node.data = node.data.replace(old, () => now);
        ours.set(node, node.data);
    };
    const all = root => {
        if (root.nodeType === Node.TEXT_NODE) return text(root);
        if (root.nodeType !== Node.ELEMENT_NODE) return;
        for (const el of [root, ...root.querySelectorAll("[placeholder],[title],[data-tip]")]) {
            for (const a of ["placeholder", "title", "data-tip"]) {
                const now = words[el.getAttribute(a)?.trim()];
                if (now) el.setAttribute(a, now);
            }
        }
        const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        while (walk.nextNode()) text(walk.currentNode);
    };
    all(document.body);
    new MutationObserver(list => {
        for (const m of list) {
            if (m.type === "characterData") text(m.target);
            else m.addedNodes.forEach(all);
        }
    }).observe(document.body, {childList: true, characterData: true, subtree: true});
};

// ---------------------------------------------------------------- the control an error is about

/** `where` is a selector such as "#{tab}_controlnet"; sections around the control are opened. */
F.pointOut = function(where) {
    const name = /^#([\w-]+)/.exec(where.replaceAll("{tab}", promptTab() || "txt2img"))?.[1], id = F.byName.get(name);
    if (id === undefined) return;
    const around = [];
    for (let n = F.nodes.get(id); n; n = n.parent) around.unshift(F.C.get(n.id));
    for (const c of around) if (c?.type === "accordion" && c.id !== id) c.el?.expandOnly?.();
    document.querySelectorAll(".pointed-out").forEach(x => x.classList.remove("pointed-out"));
    const el = document.getElementById(name);
    if (!el) return;
    el.classList.add("pointed-out");
    el.scrollIntoView({behavior: "smooth", block: "center"});
    for (const e of ["input", "click"]) el.addEventListener(e, () => el.classList.remove("pointed-out"), {capture: true, once: true});
};

// ---------------------------------------------------------------- Settings: notes beside the names, headings between the pages

function settingNotes() {
    for (const el of document.querySelectorAll("#settings [id^=setting_]:not([data-noted])")) {
        el.dataset.noted = "";
        const name = el.id.slice(8), lab = el.querySelector(".lab");
        if (!lab) continue;
        for (const [html, put] of [[opts._comments_before?.[name], "before"], [opts._comments_after?.[name], "after"]]) {
            if (!html) continue;
            const note = F.make("span", "setting-note");
            note.innerHTML = html;
            // inside a checkbox's label, so that a link in it must not flip the switch
            note.addEventListener("click", e => e.target.closest("a") && e.stopPropagation());
            put === "before" ? lab.prepend(note) : lab.append(note);
        }
    }
    const bar = document.querySelector("#settings > .tab-wrapper:not([data-headed])");
    if (!bar || !opts._categories) return;
    bar.dataset.headed = "";
    const buttons = [...bar.children], word = w => F.words?.[w] || w;
    for (const [section, category] of opts._categories) {
        buttons.find(b => b.textContent === section || b.textContent === word(section))?.before(F.make("span", "settings-category", word(category)));
    }
}
function settingsHintsShowQuicksettings() {
    requestGet("./internal/quicksettings-hint", {}, list => {
        const table = F.make("table", "popup-table");
        for (const x of list) {
            const row = table.insertRow();
            row.insertCell().textContent = x.name;
            row.insertCell().textContent = x.label;
        }
        popup(table);
    });
}
window.settingsHintsShowQuicksettings = settingsHintsShowQuicksettings;
