function submit_replacer() {
    let arguments_ = Array.from(arguments);
    galleryId = arguments_.pop();
    buttonsId = arguments_.pop();
    extraShowButtonsId = arguments_.pop();
    showSubmitButtons(buttonsId, false);

    let id = randomId();

    requestProgress(id,
        gradioApp().getElementById(galleryId + "_gallery_container"),
        gradioApp().getElementById(galleryId + "_gallery"),
        function () {
            showSubmitButtons(buttonsId, true);
            if (extraShowButtonsId) {
                showSubmitButtons(extraShowButtonsId, true);
            }
        }
    );

    let res = create_submit_args(arguments_);

    res[0] = id;

    console.log(res);
    return res;
}



titles = {
    ...titles,
    "Max resolution on detection": "If one side of the image is smaller than that, it will be resized before detection. It doesn't have effect on inpainting. Reduces vram usage and mask generation time.",
    "Mask Expand": "Mask dilation, px, relative to \"Max resolution on detection\"",
    "Extra mask expand": "Extra mask dilation on hires fix step, px, relative to \"Max resolution on detection\"",
    "Limit avoidance mask canvas resolution on creating": "Limit the canvas created by the button, using \"Max resolution on detection\" option",
    "Limit custom mask canvas resolution on creating": "Limit the canvas created by the button, using \"Max resolution on detection\" option",
    "Hires supersampling": "1.0 is the resolution of original image's crop region, but not smaller then firstpass resolution. More then 1.0 - multiplying on this number each sides. It calculates before limiting resolution, so it still can't be bigger then you set above",
    "Correct aspect ratio": "Preserve original width x height number of pixels, but follow generated mask's aspect ratio. In some cases can hide necessary context",
};


let replacer_gallery = undefined;
onAfterUiUpdate(function () {
    if (!replacer_gallery) {
        replacer_gallery = attachGalleryListeners("replacer");
    }
});


async function replacerGetCurrentSourceImg(dummy_component, isAvoid, needLimit, maxResolutionOnDetection) {
    const img = gradioApp().querySelector('#replacer_image div div img');
    let maskId = '';
    if (isAvoid) {
        maskId = 'replacer_avoidance_mask';
    } else {
        maskId = 'replacer_custom_mask';
    }
    const removeButton = gradioApp().getElementById(maskId).querySelector('button[aria-label="Remove Image"]');
    if (removeButton) {
        removeButton.click();
    }
    let resImg = img ? img.src : null;
    if (resImg && !resImg.startsWith('data:')) {
        // the server decodes a data URL; it does not fetch addresses
        const blob = await (await fetch(resImg)).blob();
        resImg = await new Promise((resolve) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.readAsDataURL(blob);
        });
    }
    return [resImg, isAvoid, needLimit, maxResolutionOnDetection];
}



async function replacer_waitForOpts() {
    for (; ;) {
        if (window.opts && Object.keys(window.opts).length) {
            return window.opts;
        }
        await new Promise(resolve => setTimeout(resolve, 100));
    }
}

var isReplacerZoomAndPanIntegrationApplied = false;

function replacerApplyZoomAndPanIntegration() {
    if (typeof window.applyZoomAndPanIntegration === "function" && !isReplacerZoomAndPanIntegrationApplied) {
        window.applyZoomAndPanIntegration("#replacer_advanced_options", ["#replacer_avoidance_mask", "#replacer_custom_mask"]);

        const maskIds = [...Array(10).keys()].map(i => `#replacer_video_mask_${i + 1}`);
        window.applyZoomAndPanIntegration("#replacer_video_masking_tab", maskIds);

        isReplacerZoomAndPanIntegrationApplied = true;
    }
}

function replacerApplyZoomAndPanIntegration_withMod() {
    if (typeof window.applyZoomAndPanIntegration === "function" && typeof window.applyZoomAndPanIntegration_replacer_mod === "function" && !isReplacerZoomAndPanIntegrationApplied) {
        window.applyZoomAndPanIntegration_replacer_mod("#replacer_advanced_options", ["#replacer_avoidance_mask", "#replacer_custom_mask"]);
        isReplacerZoomAndPanIntegrationApplied = true;
    }
}

onUiUpdate(async () => {
    if (isReplacerZoomAndPanIntegrationApplied) return;
    const opts = await replacer_waitForOpts();

    if ('set_scale_by_when_changing_upscaler' in opts) { // webui 1.9
        replacerApplyZoomAndPanIntegration();
    } else {
        replacerApplyZoomAndPanIntegration_withMod();
    }
});


function replacerRemoveInpaintDiffMaskUpload() {
    const mask = gradioApp().getElementById('replacer_inpaint_diff_mask_view');
    if (!mask) return;
    let imageContainer = mask.getElementsByClassName('image-container')[0];
    if (!imageContainer) return;
    const images = imageContainer.getElementsByTagName('img');

    if (images.length == 0) {
        imageContainer.style.visibility = 'hidden';
    } else {
        imageContainer.style.visibility = 'visible';
    }
}

onUiUpdate(replacerRemoveInpaintDiffMaskUpload);


function replacerRemoveVideoMaskUpload() {
    const maskIds = [...Array(10).keys()].map(i => `replacer_video_mask_${i + 1}`);
    maskIds.forEach((maskId) => {
        const mask = gradioApp().getElementById(maskId);
        if (!mask) return;

        const removeButton = mask.querySelector('button[title="Remove Image"]');
        if (removeButton) {
            removeButton.style.display = "none";
        }

        const imageContainer = mask.getElementsByClassName('image-container')[0];
        if (!imageContainer) return;
        const images = imageContainer.getElementsByTagName('canvas');
        if (images.length == 0) {
            imageContainer.style.visibility = 'hidden';
        } else {
            imageContainer.style.visibility = 'visible';
        }
    });
}

onUiUpdate(replacerRemoveVideoMaskUpload);


function clearReplacerGenerateTitles() {
    let ids = ['replacer_generate', 'replacer_hf_generate',
               'replacer_video_masks_detect_generate', 'replacer_video_gen_generate'];
    let els = ids.map(id => gradioApp().getElementById(id));
    // Replacer is a lazily-built tab, so these are null until it opens. Wait
    // until they all exist, then clear the tooltips in one pass.
    if (els.some(el => !el)) return false;
    els.forEach(el => { el.title = ''; });
    return true;
}

onUiLoaded(function () {
    if (clearReplacerGenerateTitles()) return;
    var obs = new MutationObserver(function () {
        if (clearReplacerGenerateTitles()) obs.disconnect();
    });
    obs.observe(gradioApp(), {childList: true, subtree: true});
});




function sendBackToReplacer() {
    let res = Array.from(arguments);

    res[1] = selected_gallery_index();

    return res;
}


function replacer_go_to_comp_tab() {
    // gradio 6 renders the tab bar as .tab-wrapper with role=tab buttons (was .tab-nav > button)
    const top = document.querySelector('#tabs');
    const tabs = top.querySelectorAll(':scope > .tab-wrapper button[role="tab"], :scope > .tab-nav > button');
    for (let i = 0; i < tabs.length; i++) {
        if (tabs[i].textContent.trim() === "Comparison") {
            tabs[i].click();
            break;
        }
    }
}


function replacer_imageComparisonloadImage() {
    let source_a = document.getElementById('replacer_image').querySelector('img');
    let source_b = document.getElementById('replacer_gallery').querySelector('img');

    if (source_a == null || source_b == null) return;

    ImageComparator.img_A.src = source_a.src;
    ImageComparator.img_B.src = source_b.src;
    ImageComparator.reset();
}


function replacer_imageComparisonAddButton() { // https://github.com/Haoming02/sd-webui-image-comparison
    // 0: Off ; 1: Text ; 2: Icon
    let option = 0;
    const is_dedicated = gradioApp().getElementById('replacer_image_comparison');
    if (is_dedicated) {
        option = 2;
        const inputs = gradioApp().getElementById('tab_sd-webui-image-comparison')?.getElementsByTagName('input');
        for (let i = 0; i < inputs.length; i++) {
            inputs[i].disabled = false;
        }
    } else {
        const config = gradioApp().getElementById('setting_comp_send_btn')?.querySelectorAll('label');
        if (!config) return;
        for (let i = 1; i < 3; i++) {
            if (config[i].classList.contains('selected')) {
                option = i;
                break;
            }
        }
    }

    if (option === 0) return true;   // feature off: nothing to add, don't retry

    // Replacer is a lazily-built tab, so image_buttons_replacer may not exist
    // yet at load. Return false so the retry below runs again once it mounts,
    // instead of throwing on .querySelector(null). Idempotent: bail if added.
    const rowHost = gradioApp().getElementById("image_buttons_replacer");
    const row = rowHost && rowHost.querySelector('.form');
    if (!row) return false;
    if (gradioApp().getElementById("replacer_send_to_comp")) return true;
    const btn = row.lastElementChild.cloneNode();

    btn.id = "replacer_send_to_comp";
    btn.title = "Send images to comparison tab.";
    if (btn.classList.contains("hidden")) {
        btn.classList.remove("hidden");
    }
    if (option === 1) {
        btn.textContent = "Send to Comparison";
    } else {
        btn.textContent = "🆚";
    }

    btn.addEventListener('click', () => {
        replacer_imageComparisonloadImage();
        replacer_go_to_comp_tab();
    });
    row.appendChild(btn);


    if (is_dedicated && gradioApp().getElementById('extras')) {
        const rowExtrasHost = gradioApp().getElementById("image_buttons_extras");
        const rowExtras = rowExtrasHost && rowExtrasHost.querySelector('.form');
        if (!rowExtras) return true;   // Extras not built yet; the replacer button is added
        const btnExtras = rowExtras.lastElementChild.cloneNode();
        btnExtras.id = "replacer_send_to_comp";
        btnExtras.title = "Send images to comparison tab.";
        if (btnExtras.classList.contains("hidden")) {
            btnExtras.classList.remove("hidden");
        }
        if (option === 1) {
            btnExtras.textContent = "Send to Comparison";
        } else {
            btnExtras.textContent = "🆚";
        }

        btnExtras.addEventListener('click', () => {
            gradioApp().getElementById('img_comp_extras').click();
            replacer_go_to_comp_tab();
        });
        rowExtras.appendChild(btnExtras);
    }

    return true;
}

onUiLoaded(function () {
    // Replacer's image buttons are in a lazily-built tab, so the button row
    // usually isn't present at load. Retry until it is (the function returns
    // false while not ready, and is idempotent once the button is added).
    if (replacer_imageComparisonAddButton()) return;
    var obs = new MutationObserver(function () {
        if (replacer_imageComparisonAddButton()) obs.disconnect();
    });
    obs.observe(gradioApp(), {childList: true, subtree: true});
});


function closeAllVideoMasks() {
    const videoMasks = document.querySelectorAll('.replacer_video_mask');
    videoMasks.forEach((mask, index) => {
        const removeButton = mask.querySelector('button[title="Remove Image"]');
        if (removeButton) {
            removeButton.click();
            const canvases = mask.querySelectorAll('canvas');
            canvases.forEach((canvas) => {
                const ctx = canvas.getContext('2d');
                if (ctx) {
                    ctx.clearRect(0, 0, canvas.width, canvas.height);
                }
                canvas.width = 0;
                canvas.height = 0;
            });
            const images = mask.querySelectorAll('img');
            images.forEach((img) => {
                img.src = '';
                img.onload = null;
                img.onerror = null;
            });
        }
    });
    return [...arguments];
}


function hideReplacerVideoOpenFolder() {
    var el = document.getElementById('replacer_video_open_folder');
    if (!el || !el.parentElement) return false;   // Replacer is a lazily-built tab
    el.parentElement.style.display = 'none';
    return true;
}

onUiLoaded(function () {
    if (hideReplacerVideoOpenFolder()) return;
    var obs = new MutationObserver(function () {
        if (hideReplacerVideoOpenFolder()) obs.disconnect();
    });
    obs.observe(gradioApp(), {childList: true, subtree: true});
});


