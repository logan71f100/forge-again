// Top bar panels, their one-line summaries and the "Recent images" memory table.
// Everything is delegated or re-queried: gradio 6 remounts the bar when a tab hides it.
(function() {
    const bar = () => gradioApp().querySelector('#quicksettings');
    const openPanel = () => gradioApp().querySelector('#quicksettings .fh-wrap.fh-shown');
    const gb = mb => (mb / 1024).toFixed(1) + ' GB';

    function setText(el, text) {
        if (el && el.textContent !== text) el.textContent = text;
    }

    function close(refocus) {
        const wrap = openPanel();
        if (!wrap) return;
        const button = wrap.querySelector('.fh-open');
        wrap.classList.remove('fh-shown');
        button.setAttribute('aria-expanded', 'false');
        if (refocus) button.focus();
    }

    function open(wrap) {
        close();
        const pop = wrap.querySelector('.fh-pop');
        pop.style.left = '';
        wrap.classList.add('fh-shown');
        wrap.querySelector('.fh-open').setAttribute('aria-expanded', 'true');
        const over = pop.getBoundingClientRect().right - (document.documentElement.clientWidth - 12);
        if (over > 0) pop.style.left = -over + 'px';
        refresh();
        loadRuns();
    }

    function refresh() {
        const root = bar();
        if (!root) return;

        const parts = root.querySelectorAll('#forge_vae_te .token').length;
        setText(root.querySelector('#fh_parts_sum'), parts ? parts + ' selected' : 'Built into the model');

        const level = root.querySelector('#forge_boost_level input')?.value.split(':')[0] || 'Off';
        root.classList.toggle('fh-boost-off', level === 'Off');

        const range = root.querySelector('#forge_gpu_weights input[type=range]');
        const sum = root.querySelector('#fh_mem_sum');
        const meter = root.querySelector('.fh-meter');
        if (range) {
            const used = Number(range.value), total = Number(range.max);
            setText(sum, gb(used) + ' model, ' + gb(total - used) + ' free');
            setText(root.querySelector('#fh_mem_split'), gb(used) + ' for the model, ' + gb(total - used) + ' for the image');
            const low = root.querySelector('#fh_mem_low');
            if (low) low.hidden = total - used >= Math.min(512, total * 0.05);
            if (meter) meter.firstElementChild.style.width = (100 * used / total) + '%';
        } else {
            setText(sum, 'Speed boost: ' + level.toLowerCase());
        }
        if (meter) meter.style.visibility = range ? '' : 'hidden';
    }

    async function loadRuns() {
        const body = gradioApp().querySelector('#fh_runs');
        if (!body) return;
        let runs;
        try {
            runs = await (await fetch('./internal/recent-runs')).json();
        } catch (e) {
            return; // server busy or restarting: keep what is shown
        }
        const rows = runs.map(r => {
            const tr = document.createElement('tr');
            const kept = gb(r.kept) + (r.raised ? ', raised by ' + Math.round(r.kept - r.setting) + ' MB' : ', your setting');
            for (const text of [r.size, kept, gb(r.peak) + ' of ' + gb(r.total)]) {
                tr.insertCell().textContent = text;
            }
            return tr;
        });
        if (!rows.length) {
            const tr = document.createElement('tr');
            const td = tr.insertCell();
            td.colSpan = 3;
            td.textContent = 'No images made since Forge started.';
            rows.push(tr);
        }
        body.replaceChildren(...rows);
    }

    document.addEventListener('click', e => {
        const button = e.target.closest?.('#quicksettings .fh-open');
        if (button) {
            const wrap = button.closest('.fh-wrap');
            if (wrap.classList.contains('fh-shown')) close(); else open(wrap);
            return;
        }
        const tune = e.target.closest?.('#quicksettings .fh-tune-toggle');
        if (tune) {
            const shown = bar().classList.toggle('fh-tuning');
            tune.setAttribute('aria-expanded', String(shown));
        }
    });
    document.addEventListener('pointerdown', e => {
        const wrap = openPanel();
        // dropdown lists are rendered outside the panel they belong to
        if (wrap && !wrap.contains(e.target) && !e.target.closest('ul.options, [role=listbox]')) close();
    });
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && !e.target.closest?.('[role=listbox], .gradio-dropdown')) close(true);
    });
    document.addEventListener('input', e => {
        if (e.target.closest?.('#quicksettings')) refresh();
    });

    // values pushed by the server change input properties, which no DOM event reports
    setInterval(refresh, 1000);
    setInterval(() => {
        if (openPanel()?.querySelector('#fh_runs')) loadRuns();
    }, 3000);
})();
