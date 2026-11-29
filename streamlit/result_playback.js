(() => {
    const settings = __PLAYBACK_CONFIG__;
    const chart = document.getElementById("{plot_id}");
    const playButton = document.getElementById("play");
    const pauseButton = document.getElementById("pause");
    const slider = document.getElementById("applied-load");
    const loadLabel = document.getElementById("load-factor");
    const steps = Number(slider.max) / Number(slider.step);
    const readyFrames = Array.from({length: steps + 1}, (_, step) => {
        const factor = step / steps;
        const coordinates = settings.nodes.map((axis, index) =>
            Float64Array.from(axis, (value, node) => value + factor * settings.offsets[index][node]));
        const data = [{x: coordinates[0], y: coordinates[1], z: coordinates[2],
            intensity: Float64Array.from(settings.intensity, value => factor * value)}];
        if (settings.edges.length) {
            const lines = coordinates.map(axis => {
                const component = new Float64Array(settings.edges.length * 3);
                settings.edges.forEach(([start, end], index) => {
                    component[3 * index] = axis[start];
                    component[3 * index + 1] = axis[end];
                    component[3 * index + 2] = NaN;
                });
                return component;
            });
            data.push({x: lines[0], y: lines[1], z: lines[2]});
        }
        return {data, traces: data.map((_, index) => index)};
    });

    let shown = steps;
    let requested = steps;
    let rendering = null;
    let generation = 0;
    const drawOptions = {mode: "immediate", frame: {duration: 0, redraw: true}, transition: {duration: 0}};

    function show(step) {
        requested = step;
        if (!rendering && step !== shown) {
            rendering = (async () => {
                while (shown !== requested) {
                    const pending = requested;
                    await Plotly.animate(chart, readyFrames[pending], drawOptions);
                    shown = pending;
                    slider.value = pending * Number(slider.step);
                    slider.setAttribute("aria-valuetext", `${slider.value}% of prescribed conditions`);
                    loadLabel.value = `${slider.value}%`;
                }
            })().finally(() => { rendering = null; });
        }
        return rendering;
    }

    function pause() {
        generation += 1;
        playButton.disabled = false;
        pauseButton.disabled = true;
    }

    async function play() {
        const current = ++generation;
        playButton.disabled = true;
        pauseButton.disabled = false;
        const first = requested === steps ? 0 : requested;
        try {
            for (let step = first; current === generation && step <= steps; step += 1) {
                await show(step);
                if (step < steps && current === generation) {
                    await new Promise(resolve => setTimeout(resolve, 95));
                }
            }
        } finally {
            if (current === generation) pause();
        }
    }

    playButton.addEventListener("click", play);
    pauseButton.addEventListener("click", pause);
    slider.addEventListener("input", () => {
        const selection = Number(slider.value) / Number(slider.step);
        pause();
        show(selection);
    });
    slider.disabled = false;
    playButton.disabled = false;
    slider.setAttribute("aria-valuetext", "100% of prescribed conditions");
    if (settings.autoplay && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) play();
})();
