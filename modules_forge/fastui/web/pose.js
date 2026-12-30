/* The pose editor: put figures in a picture, drag their joints, and hand the
   result to a ControlNet unit as its control picture. */

// Joints in the order OpenPose uses: nose, neck, right arm, left arm, right leg,
// left leg, eyes, ears. "Right" is the figure's own right.
const POSE_PARENT = [1, -1, 1, 2, 3, 1, 5, 6, 1, 8, 9, 1, 11, 12, 0, 0, 14, 15];
const POSE_LIMBS = [[1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13], [1, 0], [0, 14], [14, 16], [0, 15], [15, 17]];
const POSE_COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]];
const POSE_OTHER_SIDE = [0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10, 15, 14, 17, 16];
const POSE_JOINTS = ["Head", "Neck", "Right shoulder", "Right elbow", "Right hand", "Left shoulder", "Left elbow", "Left hand", "Right hip", "Right knee", "Right foot", "Left hip", "Left knee", "Left foot", "Right eye", "Left eye", "Right ear", "Left ear"];

const poseStanding = [[0, -60], [0, 0], [-52, 2], [-72, 72], [-80, 140], [52, 2], [72, 72], [80, 140], [-30, 140], [-34, 230], [-36, 318], [30, 140], [34, 230], [36, 318], [-11, -72], [11, -72], [-27, -64], [27, -64]];
const posed = changes => poseStanding.map((p, i) => changes[i] || p);
const POSES = {
    "Standing": poseStanding,
    "Arms up": posed({3: [-86, -58], 4: [-66, -126], 6: [86, -58], 7: [66, -126]}),
    "Arms out": posed({3: [-124, 4], 4: [-194, 2], 6: [124, 4], 7: [194, 2]}),
    "Hands on hips": posed({3: [-100, 66], 4: [-44, 124], 6: [100, 66], 7: [44, 124]}),
    "Walking": posed({3: [-68, 68], 4: [-40, 128], 6: [70, 66], 7: [96, 122], 9: [-52, 226], 10: [-84, 306], 12: [44, 228], 13: [26, 316]}),
    "Sitting": posed({3: [-66, 72], 4: [-46, 136], 6: [66, 72], 7: [46, 136], 9: [-58, 178], 10: [-54, 268], 12: [58, 178], 13: [54, 268]}),
    "Lying down": poseStanding.map(([x, y]) => [y, -x]),
};

const poseCopy = figures => figures.map(f => f.map(p => p && [...p]));
const poseSeen = f => f.filter(p => p && !p[2]);
function poseBox(f) {
    const at = f.filter(Boolean), xs = at.map(p => p[0]), ys = at.map(p => p[1]);
    return {left: Math.min(...xs), right: Math.max(...xs), top: Math.min(...ys), bottom: Math.max(...ys)};
}
function poseTurn(f, joints, [cx, cy], angle, scale = 1) {
    const cos = Math.cos(angle) * scale, sin = Math.sin(angle) * scale;
    for (const i of joints) if (f[i]) {
        const [x, y] = f[i];
        f[i][0] = cx + (x - cx) * cos - (y - cy) * sin;
        f[i][1] = cy + (x - cx) * sin + (y - cy) * cos;
    }
}
/** A joint and everything that hangs on it. */
const poseBranch = joint => POSE_PARENT.map((_, i) => i).filter(i => {
    while (i !== -1 && i !== joint) i = POSE_PARENT[i];
    return i === joint;
});

/** Draws what the OpenPose preprocessor would, so that control models know it. */
function drawPose(g, figures, width, height) {
    const size = 4 * Math.max(1, Math.min(width, height) / 512);
    for (const f of figures) {
        POSE_LIMBS.forEach(([a, b], i) => {
            const p = f[a], q = f[b];
            if (!p || !q || p[2] || q[2]) return;
            g.fillStyle = `rgb(${POSE_COLORS[i].map(v => Math.floor(v * 0.6))})`;
            g.beginPath();
            g.ellipse((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, Math.hypot(p[0] - q[0], p[1] - q[1]) / 2, size, Math.atan2(p[1] - q[1], p[0] - q[0]), 0, 7);
            g.fill();
        });
        f.forEach((p, i) => {
            if (!p || p[2]) return;
            g.fillStyle = `rgb(${POSE_COLORS[i]})`;
            g.beginPath();
            g.arc(p[0], p[1], size, 0, 7);
            g.fill();
        });
    }
}

/** OpenPose's own file format, there and back. Joints are [x, y, hidden]. */
function poseFromJson(data, width, height) {
    const one = Array.isArray(data) ? data[0] : data, W = one?.canvas_width, H = one?.canvas_height;
    if (!W || !H || !Array.isArray(one.people)) throw new Error("this is not a pose file");
    const scale = Math.min(width / W, height / H), dx = (width - W * scale) / 2, dy = (height - H * scale) / 2;
    return one.people.map(({pose_keypoints_2d: k}) => {
        if (!k || k.length < 54) return null;
        const unit = Math.max(...k.filter((_, i) => i % 3 < 2)) <= 1 ? [W, H] : [1, 1];         // some files count from 0 to 1
        const f = POSE_PARENT.map((_, i) => k[i * 3 + 2] >= 0.3 ? [k[i * 3] * unit[0] * scale + dx, k[i * 3 + 1] * unit[1] * scale + dy, false] : null);
        return f.some(Boolean) ? f : null;
    }).filter(Boolean);
}
const poseToJson = (figures, width, height) => ({
    canvas_width: width, canvas_height: height,
    people: figures.map(f => ({pose_keypoints_2d: f.flatMap(p => p && !p[2] ? [p[0], p[1], 1] : [0, 0, 0]), face_keypoints_2d: null, hand_left_keypoints_2d: null, hand_right_keypoints_2d: null})),
});

F.poseEditor = function(unit, given) {
    const tab = unit.startsWith("img2img") ? "img2img" : "txt2img";
    const width = Math.round(F.value(tab + "_width")) || 1024, height = Math.round(F.value(tab + "_height")) || 1024;
    const dialog = make("dialog", "pose"), board = make("canvas", "pose-board"), side = make("div", "pose-side"), note = make("p", "pose-note"), g = board.getContext("2d");
    const edge = Math.round(Math.max(width, height) * 0.07);          // room around the picture, so a joint outside it can be fetched back
    let figures = [], chosen = 0, stretch = false, photo = null, held = null, over = null, before = [];

    const place = (shape, share = 0.8) => {
        const b = poseBox(shape), scale = Math.min(height * share / (b.bottom - b.top), width * share / (b.right - b.left));
        return shape.map(([x, y]) => [width / 2 + (x - (b.left + b.right) / 2) * scale, height / 2 + (y - (b.top + b.bottom) / 2) * scale, false]);
    };
    const say = (text, bad) => {
        note.textContent = text;
        note.classList.toggle("bad", !!bad);
    };
    const hint = () => say(!figures.length ? "Add a figure, or start from a photo." : over ? `${POSE_JOINTS[over.joint]}: drag to pose${over.joint === 1 ? " the whole figure" : ""}, right-click to ${figures[over.figure][over.joint][2] ? "show" : "hide"}.` : "Drag a joint to pose it. Drag the neck or a limb to move the figure.");
    const keep = () => {
        before.push(poseCopy(figures));
        if (before.length > 100) before.shift();
    };
    const change = fn => () => {
        if (!figures[chosen] && fn.length) return;
        keep();
        fn(figures[chosen]);
        draw();
    };

    function draw() {
        const box = board.parentElement.getBoundingClientRect(), fit = Math.min((box.width - 2) / (width + 2 * edge), (box.height - 2) / (height + 2 * edge)), ratio = devicePixelRatio || 1;
        if (!(fit > 0)) return;
        board.width = Math.round((width + 2 * edge) * fit * ratio);
        board.height = Math.round((height + 2 * edge) * fit * ratio);
        board.style.width = (width + 2 * edge) * fit + "px";
        const k = board.width / (width + 2 * edge);
        g.setTransform(k, 0, 0, k, edge * k, edge * k);
        g.fillStyle = "#3a3a40";
        g.fillRect(-edge, -edge, width + 2 * edge, height + 2 * edge);
        g.fillStyle = "#000";
        g.fillRect(0, 0, width, height);
        if (photo) {
            const s = Math.min(width / photo.naturalWidth, height / photo.naturalHeight);
            g.globalAlpha = 0.45;
            g.drawImage(photo, (width - photo.naturalWidth * s) / 2, (height - photo.naturalHeight * s) / 2, photo.naturalWidth * s, photo.naturalHeight * s);
            g.globalAlpha = 1;
        }
        drawPose(g, figures, width, height);
        const px = ratio / k;
        figures.forEach((f, n) => f.forEach((p, i) => {
            if (!p) return;
            const lit = over && over.figure === n && over.joint === i;
            if (n !== chosen && !lit) return;
            g.beginPath();
            g.arc(p[0], p[1], (lit ? 11 : 7) * px, 0, 7);
            g.setLineDash(p[2] ? [3 * px, 3 * px] : []);
            g.lineWidth = (lit ? 2.5 : 1.5) * px;
            g.strokeStyle = lit ? "#fff" : "#ffffffa0";
            g.stroke();
        }));
        g.setLineDash([]);
        for (const b of side.querySelectorAll("[data-figure]")) b.disabled = !figures[chosen];
        side.querySelector(".pose-undo").disabled = !before.length;
        dialog.querySelector(".pose-use").disabled = !figures.some(f => poseSeen(f).length > 1);
        dialog.figures = figures;           // for checks
    }

    const spot = e => {
        const r = board.getBoundingClientRect();
        const unitPx = (width + 2 * edge) / r.width;
        return [(e.clientX - r.left) * unitPx - edge, (e.clientY - r.top) * unitPx - edge, unitPx];
    };
    function find([x, y, unitPx], touch) {
        let best = null, reach = (touch ? 26 : 16) * unitPx;
        figures.forEach((f, figure) => f.forEach((p, joint) => {
            const d = p ? Math.hypot(p[0] - x, p[1] - y) - (figure === chosen ? 0.5 * unitPx : 0) : Infinity;
            if (d < reach) [reach, best] = [d, {figure, joint}];
        }));
        if (best) return best;
        reach = 12 * unitPx;
        figures.forEach((f, figure) => POSE_LIMBS.forEach(([a, b]) => {
            const p = f[a], q = f[b];
            if (!p || !q) return;
            const dx = q[0] - p[0], dy = q[1] - p[1], t = Math.min(1, Math.max(0, ((x - p[0]) * dx + (y - p[1]) * dy) / (dx * dx + dy * dy || 1)));
            const d = Math.hypot(p[0] + t * dx - x, p[1] + t * dy - y);
            if (d < reach) [reach, best] = [d, {figure, joint: 1, whole: true}];
        }));
        return best;
    }
    board.addEventListener("pointerdown", e => {
        if (e.button) return;
        const at = spot(e);
        held = find(at, e.pointerType === "touch");
        if (!held) return;
        e.preventDefault();
        F.guard("hold pointer", () => board.setPointerCapture(e.pointerId));
        chosen = held.figure;
        held.at = at;
        held.saved = false;
        draw();
    });
    board.addEventListener("pointermove", e => {
        const at = spot(e);
        if (!held) {
            const now = find(at);
            const next = now && !now.whole ? now : null;
            board.style.cursor = now ? "grab" : "";
            if (next?.figure !== over?.figure || next?.joint !== over?.joint) {
                over = next;
                hint();
                draw();
            }
            return;
        }
        if (!held.saved) {
            keep();
            held.saved = true;
        }
        const f = figures[held.figure], joint = held.joint, parent = f[POSE_PARENT[joint]];
        at[0] = Math.min(width + edge, Math.max(-edge, at[0]));
        at[1] = Math.min(height + edge, Math.max(-edge, at[1]));
        const dx = at[0] - held.at[0], dy = at[1] - held.at[1];
        held.at = at;
        if (held.whole || joint === 1) for (const p of f) p && (p[0] += dx, p[1] += dy);
        else if (stretch || e.shiftKey || !parent) f[joint][0] = at[0], f[joint][1] = at[1];
        else poseTurn(f, poseBranch(joint), parent, Math.atan2(at[1] - parent[1], at[0] - parent[0]) - Math.atan2(f[joint][1] - parent[1], f[joint][0] - parent[0]));
        draw();
    });
    for (const end of ["pointerup", "pointercancel"]) board.addEventListener(end, () => held = null);
    board.addEventListener("contextmenu", e => {
        e.preventDefault();
        const at = find(spot(e));
        if (!at || at.whole) return;
        keep();
        const p = figures[at.figure][at.joint];
        p[2] = !p[2];
        hint();
        draw();
    });
    let wheel = 0;
    board.addEventListener("wheel", e => {
        const f = figures[chosen];
        if (!f) return;
        e.preventDefault();
        if (Date.now() - wheel > 600) keep();
        wheel = Date.now();
        resize(f, e.deltaY < 0 ? 1.05 : 1 / 1.05);
        draw();
    }, {passive: false});
    const all = POSE_PARENT.map((_, i) => i);
    const middle = f => {
        const b = poseBox(f);
        return [(b.left + b.right) / 2, (b.top + b.bottom) / 2];
    };
    const resize = (f, by) => poseTurn(f, all, middle(f), 0, by);

    function undo() {
        if (before.length) figures = before.pop();
        chosen = Math.min(chosen, Math.max(0, figures.length - 1));
        over = null;
        draw();
    }
    const add = shape => () => {
        keep();
        const f = place(shape, figures.length ? 0.6 : 0.8), shift = figures.length ? width * 0.12 * (figures.length % 2 ? 1 : -1) * Math.ceil(figures.length / 2) : 0;
        for (const p of f) p[0] += shift;
        chosen = figures.push(f) - 1;
        hint();
        draw();
    };
    function setPose(shape) {
        const old = figures[chosen];
        if (!old) return add(shape)();
        keep();
        // the same size and place as before
        const f = place(shape), size = a => Math.hypot(a[1][0] - (a[8] || a[11] || a[0])[0], a[1][1] - (a[8] || a[11] || a[0])[1]);
        if (old[1] && (old[8] || old[11] || old[0])) {
            resize(f, size(old) / size(f) || 1);
            const dx = old[1][0] - f[1][0], dy = old[1][1] - f[1][1];
            for (const p of f) p[0] += dx, p[1] += dy;
        }
        figures[chosen] = f;
        draw();
    }

    async function fromPhoto(file) {
        const reader = new FileReader();
        const url = await new Promise((yes, no) => {
            reader.onload = () => yes(reader.result);
            reader.onerror = () => no(new Error("the picture could not be read"));
            reader.readAsDataURL(file);
        });
        const img = new Image();
        img.src = url;
        await img.decode();
        photo = img;
        draw();
        say("Finding the people in the photo\u2026");
        dialog.classList.add("busy");
        try {
            const found = await F.api("/controlnet/detect", {body: {controlnet_module: "dw_openpose_full", controlnet_input_images: [url.split(",")[1]], controlnet_processor_res: 768}});
            const people = poseFromJson(found.poses?.[0], width, height);
            if (!people.length) return say("No people were found. You can still place a figure over the photo.", true);
            keep();
            figures = people;
            chosen = 0;
            say(`Found ${people.length === 1 ? "one person" : people.length + " people"}. Drag the joints to change the pose.`);
        } finally {
            dialog.classList.remove("busy");
            draw();
        }
    }
    const trying = (what, fn) => async(...a) => {
        try {
            await fn(...a);
        } catch (e) {
            say(`${what} did not work: ${e.message || e}`, true);
        }
    };

    const button = (text, fn, cls = "", title = "") => {
        const b = make("button", "gbtn " + cls, text);
        b.type = "button";
        b.title = title;
        b.addEventListener("click", fn);
        return b;
    };
    const forFigure = b => (b.dataset.figure = "", b);
    const picker = (text, accept, fn, title) => {
        const input = make("input");
        input.type = "file";
        input.accept = accept;
        input.hidden = true;
        input.addEventListener("change", () => {
            const f = input.files[0];
            input.value = "";
            if (f) fn(f);
        });
        const b = button(text, () => input.click(), "", title);
        b.append(input);
        return b;
    };
    const group = (title, ...items) => {
        const box = make("div", "pose-group"), row = make("div", "pose-buttons");
        row.append(...items);
        box.append(make("div", "lab", title), row);
        return box;
    };
    const lengths = make("label", "checkrow"), tick = make("input");
    tick.type = "checkbox";
    tick.checked = true;
    tick.addEventListener("change", () => stretch = !tick.checked);
    lengths.title = "Untick it, or hold Shift, to make a limb shorter: that is how one that points at the viewer looks.";
    lengths.append(tick, make("span", "lab", "Keep limb lengths"));

    side.append(
        group("Figures", button("Add a figure", add(poseStanding)), forFigure(button("Remove", change(f => {
            figures.splice(figures.indexOf(f), 1);
            chosen = Math.max(0, chosen - 1);
            over = null;
            hint();
        })))),
        group("Start from", ...Object.entries(POSES).map(([name, shape]) => button(name, () => setPose(shape)))),
        group("Chosen figure",
            forFigure(button("Bigger", change(f => resize(f, 1.1)))), forFigure(button("Smaller", change(f => resize(f, 1 / 1.1)))),
            forFigure(button("Turn left", change(f => poseTurn(f, all, middle(f), -Math.PI / 24)))), forFigure(button("Turn right", change(f => poseTurn(f, all, middle(f), Math.PI / 24)))),
            forFigure(button("Mirror", change(f => {
                const x = middle(f)[0];
                figures[chosen] = POSE_OTHER_SIDE.map(i => f[i] && [2 * x - f[i][0], f[i][1], f[i][2]]);
            }))),
            forFigure(button("Face away", change(f => {
                const away = !(f[0] && f[0][2]), n = figures[chosen] = POSE_OTHER_SIDE.map(i => f[i]);
                for (const i of [0, 14, 15]) if (n[i]) n[i][2] = away;
            }), "", "Shows the figure from behind, or from the front again"))),
        lengths,
        group("Photo", picker("Pose from a photo", "image/*", trying("Reading the photo", fromPhoto), "Finds the people in a photo and copies their poses"), button("Hide photo", () => {
            photo = null;
            draw();
        })),
        group("Pose file", picker("Open", ".json", trying("Opening the pose", async f => {
            const people = poseFromJson(JSON.parse(await f.text()), width, height);
            keep();
            figures = people;
            chosen = 0;
            hint();
            draw();
        })), button("Save", () => {
            const a = make("a");
            a.href = URL.createObjectURL(new Blob([JSON.stringify(poseToJson(figures, width, height))], {type: "application/json"}));
            a.download = "pose.json";
            a.click();
            setTimeout(() => URL.revokeObjectURL(a.href), 5000);
        })),
        button("Undo", undo, "pose-undo"));

    const close = () => {
        watch.disconnect();
        dialog.close();
        dialog.remove();
    };
    const use = button("Use this pose", trying("Handing over the pose", async() => {
        const out = make("canvas");
        out.width = width;
        out.height = height;
        const o = out.getContext("2d");
        o.fillRect(0, 0, width, height);
        drawPose(o, figures, width, height);
        const blob = await new Promise(r => out.toBlob(r, "image/png"));
        F.guard("remember pose", () => localStorage.setItem(F.key("pose"), JSON.stringify(poseToJson(figures, width, height))));
        await usePose(unit, new File([blob], "pose.png", {type: "image/png"}));
        close();
    }), "primary pose-use");
    const stage = make("div", "pose-stage"), foot = make("div", "pose-foot");
    stage.append(board);
    foot.append(note, button("Cancel", close), use);
    dialog.append(stage, side, foot);
    dialog.setAttribute("aria-label", "Pose editor");
    dialog.addEventListener("cancel", e => {
        e.preventDefault();
        close();
    });
    dialog.addEventListener("keydown", e => {
        e.stopPropagation();                    // Esc closes this; it does not stop a run
        if (e.key === "Escape") {
            e.preventDefault();
            close();
        } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
            e.preventDefault();
            undo();
        } else if (e.key === "Delete" && figures[chosen]) {
            keep();
            figures.splice(chosen, 1);
            chosen = 0;
            draw();
        }
    });
    const watch = new ResizeObserver(() => draw());
    document.body.append(dialog);
    dialog.showModal();
    F.guard("last pose", () => figures = poseFromJson(given || JSON.parse(localStorage.getItem(F.key("pose"))), width, height));
    if (!figures.length) figures = [place(poseStanding)];
    hint();
    watch.observe(stage);
    use.focus();
};

/** Make the picture the control picture of a unit, and set the unit up for it. */
async function usePose(unit, file) {
    const part = name => F.byName.get(`${unit}_controlnet_${name}`), body = document.getElementById(`${unit}_controlnet_type_filter_radio`)?.closest(".input-accordion");
    const own = F.C.get(part("same_img2img_checkbox"));         // Img2img uses its own picture until this is ticked
    if (own && !own.value) await F.set(own.id, true, "user");
    const input = await poseWait(() => document.querySelector(`#${CSS.escape(unit)}_input_image input[type=file]`));
    if (!input) throw new Error("this unit has no place for a picture");
    const box = body.querySelector(".input-accordion-checkbox");
    if (box && !box.checked) box.click();
    if (F.get(part("type_filter_radio")) !== "OpenPose") await F.set(part("type_filter_radio"), "OpenPose", "user");
    await F.set(part("preprocessor_dropdown"), "None", "user");
    const files = new DataTransfer();
    files.items.add(file);
    input.files = files.files;
    input.dispatchEvent(new Event("change", {bubbles: true}));
    const model = F.get(part("model_dropdown"));
    if (!model || model === "None") F.toast("The pose is in place, but there is no pose model for ControlNet to use it with. Choose one under Model.", "warning");
}
async function poseWait(find) {
    for (let i = 0; i < 40; i++) {
        const found = find();
        if (found) return found;
        await new Promise(r => setTimeout(r, 50));
    }
}

// A button in every ControlNet unit, and the old editor's own buttons lead here too.
onUiUpdate(() => {
    for (const row of document.querySelectorAll(".controlnet_main_options:not(.has-pose)")) {
        const id = row.querySelector("[id$=_controlnet_pixel_perfect_checkbox]")?.id;
        if (!id) continue;
        row.classList.add("has-pose");
        const b = make("button", "gbtn pose-open", "Pose a figure\u2026");
        b.type = "button";
        b.title = "Pose figures by dragging their limbs, and use them as the control picture";
        b.addEventListener("click", () => F.poseEditor(id.replace("_controlnet_pixel_perfect_checkbox", "")));
        row.append(b);
    }
});
const poseUnit = el => el.closest(".input-accordion")?.querySelector("[id$=_controlnet_pixel_perfect_checkbox]")?.id.replace("_controlnet_pixel_perfect_checkbox", "");
document.addEventListener("click", e => {
    const edit = e.target.closest?.(".cnet-edit-pose"), unit = edit && poseUnit(edit);
    if (!unit) return;
    e.stopImmediatePropagation();
    e.preventDefault();
    const link = edit.closest(".cnet-generated-image-group")?.querySelector(".cnet-download-pose a")?.getAttribute("href") || "";
    let pose = null;
    F.guard("read pose", () => pose = JSON.parse(atob(link.split(",")[1])));
    F.poseEditor(unit, pose);
}, true);
document.addEventListener("change", async e => {
    const input = e.target.closest?.(".cnet-upload-pose input"), unit = input && poseUnit(input), file = input?.files[0];
    if (!unit || !file) return;
    e.stopImmediatePropagation();
    input.value = "";
    try {
        F.poseEditor(unit, JSON.parse(await file.text()));
    } catch {
        F.toast("This is not a pose file.", "warning");
    }
}, true);
