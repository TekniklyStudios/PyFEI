export default function ({ parentElement, data, setTriggerValue }) {
    const host = parentElement instanceof ShadowRoot ? parentElement.host : parentElement;
    let container;
    let chart;
    let gesture;
    let bindTimer;
    let releaseTimer;
    const moveTolerance = 5;

    function press(event) {
        clearTimeout(releaseTimer);
        gesture = event.button === 0 && event.target instanceof HTMLCanvasElement ? {
            pointer: event.pointerId, x: event.clientX, y: event.clientY, triangle: null,
            dragged: false, released: false
        } : null;
    }

    function move(event) {
        if (!gesture || event.pointerId !== gesture.pointer) return;
        if (Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y) > moveTolerance) {
            gesture.dragged = true;
        }
    }

    function emitHit() {
        if (!gesture || !gesture.released || gesture.dragged || gesture.triangle === null) return;
        const triangle = gesture.triangle;
        gesture = null;
        setTriggerValue("hit", { mesh: data.mesh, triangle });
    }

    function release(event) {
        move(event);
        if (!gesture || event.pointerId !== gesture.pointer) return;
        gesture.released = true;
        emitHit();
        // Plotly can emit the cell index on the next animation frame.
        releaseTimer = setTimeout(() => { gesture = null; }, 100);
    }

    function recordCanvasHit(event) {
        if (!gesture || gesture.dragged || event.button !== 0 || !(event.target instanceof HTMLCanvasElement)) return;
        // The canvas handles mousedown first. In the pinned Plotly WebGL renderer it
        // records the exact depth-tested cell synchronously, even if pointer-up
        // arrives before Plotly has a chance to emit plotly_click on the next frame.
        const scene = chart._fullLayout?.scene?._scene;
        const selected = scene?.glplot?.selection;
        const rect = event.target.getBoundingClientRect();
        if (!selected?.object || selected.distance !== 0 || !(selected.buttons & 1)
            || Math.abs(selected.mouse[0] - (event.clientX - rect.left)) > 2
            || Math.abs(selected.mouse[1] - (event.clientY - rect.top)) > 2) return;
        const trace = selected.object._trace?.data;
        const triangle = trace?.meta?.triangleIds?.[selected.data.index];
        if (Number.isInteger(triangle)) gesture.triangle = triangle;
    }

    function cancel() {
        gesture = null;
    }

    function nativeHit(event) {
        if (!gesture || gesture.dragged || chart._fullLayout?.scene?._scene?.glplot?.selection?.distance !== 0) return;
        const point = event.points?.[0];
        const triangle = point?.data?.meta?.triangleIds?.[point.pointNumber];
        if (Number.isInteger(triangle)) {
            gesture.triangle = triangle;
            emitHit();
        }
    }

    function detach() {
        if (!chart) return;
        chart.removeListener?.("plotly_click", nativeHit);
        chart.removeEventListener("mousedown", recordCanvasHit);
        chart.removeEventListener("pointerdown", press, true);
        chart.removeEventListener("pointermove", move, true);
        chart.removeEventListener("pointerup", release, true);
        chart.removeEventListener("pointercancel", cancel, true);
        chart.removeEventListener("pointerleave", cancel, true);
        chart = null;
        cancel();
    }

    function bind() {
        if (!container?.isConnected) {
            container = host.closest(".st-key-boundary-pick-chart");
            if (!container) return;
            observer.disconnect();
            observer.observe(container, { childList: true, subtree: true });
        }
        const plot = container.querySelector(".js-plotly-plot");
        if (!plot?.on) return;
        if (plot === chart) return;
        detach();
        chart = plot;
        chart.addEventListener("mousedown", recordCanvasHit);
        chart.addEventListener("pointerdown", press, true);
        chart.addEventListener("pointermove", move, true);
        chart.addEventListener("pointerup", release, true);
        chart.addEventListener("pointercancel", cancel, true);
        chart.addEventListener("pointerleave", cancel, true);
        chart.on("plotly_click", nativeHit);
        clearInterval(bindTimer);
    }

    // React can mount the chart before or after this companion. Watch its container
    // for replacement as well as waiting briefly for Plotly to initialize.
    const observer = new MutationObserver(bind);
    let probes = 0;
    bindTimer = setInterval(() => {
        bind();
        if (++probes >= 60) clearInterval(bindTimer);
    }, 75);
    bind();
    return () => {
        observer.disconnect();
        clearInterval(bindTimer);
        clearTimeout(releaseTimer);
        detach();
    };
}
