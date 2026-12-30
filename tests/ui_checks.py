"""Drives the page in a real browser, the way a person would.

    python tests/run_tests.py --ui                      starts its own server
    python tests/ui_checks.py http://127.0.0.1:7860     uses one that is running

The second way changes the mode and saves and deletes a profile of its own on that
server. Needs Playwright, which nothing else does:

    venv\\Scripts\\python -m pip install playwright
    venv\\Scripts\\python -m playwright install chromium
"""

import os
import re
import sys
import tempfile
import urllib.error
import urllib.request

OLD_PROFILE = "from an earlier version"
INFO = ('a <b>red</b> ball, (grass:1.2)\nNegative prompt: blurry\n'
        'Steps: 7, Sampler: Euler, Schedule type: Karras, CFG scale: 4.5, Seed: 12345, Size: 384x320, Version: test')
TABS = ("img2img", "extras", "pnginfo", "modelmerger", "settings", "extensions")


class Page:
    """One visitor."""

    def __init__(self, browser, base, context=None):
        self.context = context or browser.new_context(viewport={"width": 1500, "height": 1000})
        self.page = self.context.new_page()
        self.page.set_default_timeout(15000)
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)[:250]))
        self.answer = ""        # what to type when the page asks for a name
        self.page.on("dialog", lambda d: d.accept(self.answer if d.type == "prompt" else None))
        self.page.goto(base)
        self.ready()

    def ready(self):
        self.page.wait_for_function("document.documentElement.dataset.ready", timeout=60000)

    def js(self, code, *args):
        return self.page.evaluate(code, *args)

    def until(self, code, arg=None, seconds=15):
        """Wait for something to become true, and say whether it did."""
        try:
            self.page.wait_for_function(code, arg=arg, timeout=seconds * 1000)
            return True
        except Exception:
            return False

    def tab(self, name):
        self.js("n => document.querySelector(`#tabs > .tab-wrapper button[aria-controls=tab_${n}]`).click()", name)
        self.until("n => (document.getElementById('tab_' + n)?.querySelectorAll('.ctl, button, textarea').length || 0) > 3", name)

    def value(self, name):
        return self.js("n => F.value(n)", name)

    def said(self):
        return self.js("[...document.querySelectorAll('.toast .words')].map(x => x.textContent)")

    def close(self):
        self.context.close()


def pictures(folder):
    """A plain picture, and one that carries generation settings."""
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    plain, made = os.path.join(folder, "plain.png"), os.path.join(folder, "made.png")
    Image.new("RGB", (256, 192), (30, 120, 200)).save(plain)
    meta = PngInfo()
    meta.add_text("parameters", INFO)
    Image.new("RGB", (384, 320), (150, 190, 230)).save(made, pnginfo=meta)
    return plain, made


def run(base, record, can_generate=True):
    """`record(name, passed, detail)` is called once for each check."""
    from playwright.sync_api import sync_playwright
    base = base.rstrip("/") + "/"

    with sync_playwright() as pw, tempfile.TemporaryDirectory(prefix="forge-ui-") as folder:
        browser = pw.chromium.launch()
        plain, made = pictures(folder)
        errors = []

        # ------------------------------------------------------------ groups

        def typing(p):
            p.page.fill("#txt2img_prompt textarea", "typed by the test")
            record("prompt accepts and keeps input", p.until("F.value('txt2img_prompt') === 'typed by the test'"), p.value("txt2img_prompt"))
            p.page.wait_for_timeout(900)            # what was typed is kept a moment later
            p.page.reload()
            p.ready()
            record("what was typed survives a refresh", p.until("F.value('txt2img_prompt') === 'typed by the test'"), p.value("txt2img_prompt"))

        def last_session(p):
            p.page.fill("#txt2img_prompt textarea", "from the last session")
            p.page.fill("#txt2img_steps input[type=number]", "33")
            p.until("F.value('txt2img_steps') === 33")
            p.page.wait_for_timeout(900)
            p.page.close()
            p.page = p.context.new_page()
            p.page.goto(base)
            p.ready()
            fresh = p.value("txt2img_prompt")
            p.page.wait_for_timeout(900)
            p.page.reload()                         # looking first must not lose it
            p.ready()
            p.page.click("#restore_last")
            back = p.until("F.value('txt2img_prompt') === 'from the last session' && F.value('txt2img_steps') === 33")
            record("the last session can be restored", fresh != "from the last session" and back, f"new page {fresh!r}, then {p.value('txt2img_prompt')!r}")

        def panels(p):
            p.page.click("#txt2img_hr .label-wrap")
            on = p.until("F.value('txt2img_hr-checkbox') === true")
            p.page.click("#txt2img_hr .label-wrap")
            off = p.until("F.value('txt2img_hr-checkbox') === false")
            record("Hires. fix follows its panel", on and off, f"open {on}, closed {off}")
            p.js("F.pointOut('#{tab}_controlnet')")
            record("an error points at its control", p.js("document.getElementById('txt2img_controlnet').classList.contains('pointed-out')"))

        def assistant(p):
            p.page.click("#assistant")
            p.page.wait_for_selector(".fai-input", state="visible")
            p.page.wait_for_timeout(500)
            cut = p.js("""(() => { const box = document.getElementById('fai-panel').getBoundingClientRect();
                return [...document.querySelectorAll('#fai-panel button, #fai-panel select, #fai-panel textarea')].filter(e => e.offsetWidth)
                    .filter(e => { const r = e.getBoundingClientRect(); return r.right > box.right + 1 || r.left < box.left - 1; })
                    .map(e => e.className + ' ' + e.textContent.slice(0, 12)); })()""")
            record("every button of the assistant is inside its window", not cut, str(cut))

        def every_tab(p):
            for name in TABS:
                p.tab(name)
                state = p.js("""n => { const t = document.getElementById('tab_' + n);
                    return [t.querySelectorAll('.ctl, input, textarea, tr').length, t.querySelectorAll('.broken').length,
                            [...t.querySelectorAll('input, textarea, select')].filter(x => x.offsetParent).length,
                            [...t.querySelectorAll('input, textarea, select')].filter(x => x.offsetParent && !x.disabled).length]; }""", name)
                shown, broken, fields, usable = state
                record(f"{name} tab opens", shown > 0 and not broken, f"{shown} controls, {broken} broken")
                record(f"{name} tab can be used", not fields or usable > 0, f"{usable} of {fields} fields enabled")

        def send(where):
            """PNG Info to a tab that was never opened."""
            def check(p):
                p.tab("pnginfo")
                p.page.set_input_files("#pnginfo_image input[type=file]", made)
                p.until("document.getElementById('tab_pnginfo').innerText.includes('Seed: 12345')")
                p.page.locator("#tab_pnginfo button", has_text=re.compile(rf"(send to )?{where}$", re.I)).first.click()
                arrived = p.until("""where => { const at = {txt2img: '#tab_txt2img', img2img: '#img2img_image', inpaint: '#img2maskimg', extras: '#extras_image'}[where];
                    return where === 'txt2img' ? F.value('txt2img_steps') === 7
                        : [...document.querySelectorAll(at + ' img')].some(i => i.naturalWidth === 384 && i.offsetParent); }""", where)
                record(f"Send to {where}: arrives in a tab not opened before", arrived, str(p.said()))
                if where != "extras":
                    t = "txt2img" if where == "txt2img" else "img2img"
                    p.until("t => F.value(t + '_steps') === 7", t)
                    got = [p.value(f"{t}_{k}") for k in ("prompt", "neg_prompt", "steps", "cfg_scale", "width", "height", "sampling", "scheduler")]
                    want = [INFO.split("\n")[0], "blurry", 7, 4.5, 384, 320, "Euler", "Karras"]
                    record(f"Send to {where}: settings arrive", got == want, str(got))
            check.__name__ = f"Send to {where}"
            return check

        def canvas(p):
            p.tab("img2img")
            p.page.set_input_files("#img2img_image input[type=file]", plain)
            shown = p.until("[...document.querySelectorAll('#img2img_image img')].some(i => i.naturalWidth === 256)")
            sent = p.until("[...F.C.values()].some(c => (c.props.elem_classes || []).includes('logical_image_background') && c.value)")
            record("img2img canvas takes a picture", shown and sent, f"shown {shown}, sent {sent}")
            p.page.click("#img2img_detect_image_size_btn")
            record("size is read from the picture", p.until("F.value('img2img_width') === 256 && F.value('img2img_height') === 192"),
                   f"{p.value('img2img_width')}x{p.value('img2img_height')}")
            p.js("switch_to_inpaint()")
            record("the inpaint tab is known by its number", p.until("get_tab_index('mode_img2img') === 2"), str(p.js("get_tab_index('mode_img2img')")))
            before = p.js("F.comp('resize_mode').value")
            p.page.locator("#resize_mode .radio >> nth=1").click()
            record("resize mode can be changed", p.until("b => F.comp('resize_mode').value !== b", before), str(before))

        def words(p):
            p.js("[...document.querySelectorAll('#txt2img_extra_tabs .tab-wrapper button')].find(b => b.textContent.trim() === 'Lora').click()")
            p.until("!!document.querySelector('.words-bar')")
            p.page.fill("#txt2img_prompt textarea", "cat, a (cat:1.2), category <lora:cat_01:0.8>")
            box = p.page.locator(".words-bar").first
            box.locator("input").nth(0).fill("cat")
            box.locator("input").nth(1).fill("dog")
            box.locator("button", has_text="Replace").click()
            now = p.value("txt2img_prompt")
            box.locator("button", has_text="Undo").click()
            record("a word is replaced in the prompt, and back", now == "dog, a (dog:1.2), category <lora:cat_01:0.8>" and p.value("txt2img_prompt").startswith("cat, "), now)

        def networks(p):
            if not p.js("[...F.C.values()].find(c => c.props.label === 'Checkpoint').props.choices.map(c => String(c[0]))"):
                return          # no checkpoints here, so no cards
            p.page.click("#txt2img_extra_tabs button[aria-controls=txt2img_checkpoints]")
            found = p.until("document.querySelectorAll('#txt2img_checkpoints .card').length > 0")
            shown = "[...document.querySelectorAll('#txt2img_checkpoints .card')].filter(c => !c.hidden && c.offsetParent).length"
            total = p.js(shown)
            p.page.locator("#txt2img_checkpoints input[type=search], #txt2img_checkpoints .cards-bar input").first.fill("no-such-file-zz")
            record("cards are listed and searched", found and p.until(shown + " === 0"), f"{total} before, {p.js(shown)} after")

        def modes(p):
            files = "[...F.C.values()].find(c => c.props.label === 'Checkpoint').props.choices.map(c => String(c[0]))"
            first = p.value("forge_ui_preset")
            seen = {}
            for mode in [m for m in ("sd", "xl", "flux") if m != first] + [first]:
                p.js("m => F.setByName('forge_ui_preset', m, 'user')", mode)
                right = p.until("m => F.value('txt2img_width') === opts[m + '_t2i_width'] && F.value('txt2img_sampling') === opts[m + '_t2i_sampler']", mode)
                record(f"mode {mode}: its own size and sampler", right, str([p.value("txt2img_width"), p.value("txt2img_sampling")]))
                p.page.wait_for_timeout(500)
                seen[mode] = tuple(p.js(files))
            lists = set(seen.values())
            record("each mode has its own checkpoint list", len(lists) > 1 or not any(lists), str({m: len(v) for m, v in seen.items()}))

        def profiles(p):
            mine = "zz browser test"
            gone = "n => ![...document.querySelectorAll('#preset option')].some(o => o.textContent === n)"
            steps = "s => F.value('txt2img_steps') === s"
            p.js("() => { F.setByName('txt2img_steps', 31, 'user'); }")
            p.answer = mine
            p.page.click("#preset_save")
            try:
                saved = p.until("n => document.getElementById('preset').value === n", mine)
                record("settings can be saved under a name", saved, str(p.said()))
                p.js("() => { F.setByName('txt2img_steps', 9, 'user'); }")
                p.page.reload()
                p.ready()
                p.page.wait_for_selector(f'#preset option[value="{mine}"]', state="attached")
                p.page.select_option("#preset", mine)
                record("a saved profile is applied", p.until(steps, 31), str(p.value("txt2img_steps")))
                p.page.click("#preset_delete")
                record("a saved profile can be deleted", p.until(gone, mine), str(p.said()))
            finally:
                request = urllib.request.Request(base + "fastui/presets/" + mine.replace(" ", "%20"), method="DELETE")
                try:
                    urllib.request.urlopen(request, timeout=20).close()
                except urllib.error.HTTPError:
                    pass        # the page has deleted it, as it should
            if p.page.query_selector(f'#preset option[value="classic:{OLD_PROFILE}"]'):     # put there by run_tests.py
                p.page.select_option("#preset", "classic:" + OLD_PROFILE)
                right = p.until("F.value('txt2img_steps') === 33 && F.value('txt2img_hr-checkbox') === true")
                record("a profile from an earlier version is applied", right, str(p.value("txt2img_steps")))
                p.page.click("#preset_delete")
                record("a profile from an earlier version can be deleted", p.until(gone, OLD_PROFILE), str(p.said()))

        def generate(p):
            """Two visitors at once; each has to get the picture they asked for."""
            q = Page(browser, base)
            both = (("first", p), ("second", q))
            for name, who in both:
                who.js("""() => { F.setByName('txt2img_width', 128); F.setByName('txt2img_height', 128);
                                  F.setByName('txt2img_steps', 2); F.setByName('txt2img_seed', 7); }""")
                who.page.fill("#txt2img_prompt textarea", f"visitor {name}")
                who.page.click("#txt2img_generate")
            for name, who in both:
                done = who.until("F.comp('txt2img_gallery').value?.length > 0 && !F.isRunning()", seconds=240)
                info = who.js("document.getElementById('html_info_txt2img').textContent")
                record(f"Generate: the {name} visitor's picture arrives", done and f"visitor {name}" in info, f"{info[:80]} {who.said()}")
            p.page.click("#txt2img_send_to_img2img")
            record("Send to img2img from the gallery",
                   p.until("[...document.querySelectorAll('#mode_img2img img')].some(i => i.offsetParent && i.naturalWidth === 128)"), str(p.said()))

            # One is running and one is waiting: Interrupt is about the picture of its own tab.
            p.page.click("#tabs > .tab-wrapper button[aria-controls=tab_txt2img]")
            for who, steps in ((p, 60), (q, 20)):
                who.js("s => { F.set(F.byName.get('txt2img_gallery'), null); F.setByName('txt2img_steps', s); F.setByName('txt2img_width', 384); F.setByName('txt2img_height', 384); }", steps)
                who.page.click("#txt2img_generate")
                who.page.wait_for_timeout(600)
            q.page.click("#txt2img_interrupt")
            gone = q.until("!F.isRunning()", seconds=5)
            record("Interrupt takes a waiting picture out of the line at once", gone and not q.js("F.comp('txt2img_gallery').value?.length"), str(q.said()))
            record("Interrupt leaves the running picture alone", p.js("F.isRunning()"), str(p.said()))
            done = p.until("F.comp('txt2img_gallery').value?.length > 0 && !F.isRunning()", seconds=240)
            record("the running picture is finished", done and "Steps: 60" in p.js("document.getElementById('html_info_txt2img').textContent"), str(p.said()))
            q.page.fill("#txt2img_prompt textarea", "one two three four")
            q.page.click("#txt2img_generate")
            record("the next picture is made as usual", q.until("F.comp('txt2img_gallery').value?.length > 0 && !F.isRunning()", seconds=240), str(q.said()))
            counted = q.until("document.getElementById('txt2img_token_counter').textContent.trim() === '4/75'", seconds=8)
            record("the prompt is counted after a run that began right away", counted, q.js("document.getElementById('txt2img_token_counter').textContent"))
            errors.extend(q.errors)
            q.close()

        # ------------------------------------------------------------ run

        groups = [typing, last_session, panels, assistant, every_tab, *map(send, ("txt2img", "img2img", "inpaint", "extras")), canvas, words, networks, modes, profiles]
        if can_generate:
            groups.append(generate)
        for group in groups:
            p = None
            try:
                p = Page(browser, base)
                group(p)
            except Exception as e:
                record(f"{group.__name__} ran to the end", False, f"{type(e).__name__}: {str(e)[:300]}")
            finally:
                if p:
                    errors.extend(p.errors)
                    p.close()
        record("no errors in the page's scripts", not errors, "; ".join(dict.fromkeys(errors))[:400])
        browser.close()


if __name__ == "__main__":
    failed = []

    def say(name, passed, detail=""):
        print("ok  " if passed else "FAIL", name, "" if passed else detail)
        if not passed:
            failed.append(name)

    run(sys.argv[1], say)
    print(f"{len(failed)} failed")
    sys.exit(1 if failed else 0)
