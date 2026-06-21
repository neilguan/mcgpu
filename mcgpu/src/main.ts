// src/main.ts
// Entry point. Wires canvas + WebGPU device + Engine + camera/input.
import * as C from './camera';
import * as G from './gpu';
import * as W from './world';
import { Engine } from './engine';

const status = document.getElementById('status')!;
const f3 = document.getElementById('f3')!;
const loader = document.getElementById('loader')!;
const loaderFill = loader.querySelector('.fill') as HTMLElement;
const loaderStatus = loader.querySelector('.status') as HTMLElement;

async function main() {
    const canvas = document.getElementById('gpu') as HTMLCanvasElement;
    // ponytail: fixed canvas size = window inner; no HiDPI handling yet.
    // Ceiling: looks pixelated on ≥2x DPR displays. Upgrade: devicePixelRatio-aware sizing.
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(window.innerWidth * dpr);
    canvas.height = Math.floor(window.innerHeight * dpr);

    let gpu: G.GpuResources;
    try {
        gpu = await G.initGpu(canvas);
    } catch (e) {
        // ponytail: loader overlay (z-index 100) hides #status, so surface
        // the error on the loader itself. User can see it without devtools.
        loaderFill.style.background = '#e55';
        loaderStatus.textContent = `GPU init failed: ${e instanceof Error ? e.message : String(e)}`;
        console.error(e);
        return;
    }

    const camera = new C.Camera([0, 250, 0], 0, -0.3);  // start high, drop to surface
    const engine = new Engine(gpu, camera);

    let spawnResolved = false;

    // ---- Input ----
    const keysDown = new Set<string>();
    let mouseLocked = false;
    let f3Visible = false;

    // ponytail: click canvas → request pointer lock (browser requires user
    // gesture; cannot auto-lock on page load). Esc unlocks. F also toggles.
    canvas.addEventListener('click', () => {
        if (!mouseLocked) {
            canvas.requestPointerLock();
        }
    });

    // bug_hunt_28: was using Keyboard Lock API (navigator.keyboard.lock) to
    // capture gameplay keys + dangerous Chrome accelerators (Ctrl+T, Ctrl+D,
    // Ctrl+W, F5). But lock() requires fullscreen, and in fullscreen Chrome
    // intercepts Backquote/F3/V etc before the page sees them — debug overlay
    // keys stopped working entirely. --app mode already suppresses most
    // accelerators (no tabs, no bookmarks bar), so the only real risk is
    // Ctrl+W closing the window. Targeted guard below handles just that
    // without breaking sprint (sprint = any Ctrl, forward = W, and
    // preventDefault on Ctrl+W still dispatches keydown to keysDown).
    document.addEventListener('keydown', (e) => {
        // Suppress browser shortcuts while pointer locked so Ctrl+W / Ctrl+D etc.
        // don't close tab / bookmark / hijack the session.
        if (mouseLocked && (e.ctrlKey || e.metaKey || e.altKey)) {
            e.preventDefault();
        }
        keysDown.add(e.code);
        if (e.ctrlKey && (e.code === 'KeyW' || e.code === 'KeyR' || e.code === 'KeyQ')) {
            // ponytail: prevent Ctrl+W (close window) / Ctrl+R (reload) /
            // Ctrl+Q (quit) which are the only dangerous --app accels.
            // Sprint is on Ctrl, so sprint+W still works — preventDefault
            // stops the browser action but keydown still fires.
            e.preventDefault();
        }
        if (e.code === 'KeyF') {
            if (mouseLocked) document.exitPointerLock();
            else canvas.requestPointerLock();
        } else if (e.code === 'F3') {
            // bug_hunt_28: F3 = MC debug overlay. preventDefault stops
            // Chrome find-in-page from opening.
            e.preventDefault();
            toggleDebug();
        } else if (e.code === 'KeyB') {
            // ponytail: reset bench counters + log prior throughput to console.
            const before = engine.benchReport();
            engine.resetBench();
            console.log(`[bench] reset f${engine.frameCounter} (was: gen ${before.genPerSec}/s, mesh ${before.meshPerSec}/s, ${before.totalGen}+${before.totalMesh} chunks in ${(before.elapsedMs / 1000).toFixed(1)}s)`);
        }
    });
    function toggleDebug() {
        f3Visible = !f3Visible;
        f3.classList.toggle('hidden', !f3Visible);
    }
    document.addEventListener('keyup', (e) => {
        keysDown.delete(e.code);
    });

    document.addEventListener('pointerlockchange', () => {
        mouseLocked = document.pointerLockElement === canvas;
    });

    document.addEventListener('mousemove', (e) => {
        if (!mouseLocked) return;
        camera.rotateBy(e.movementX, e.movementY);
    });

    // ---- Block interaction (mouse + hotbar) ----
    // ponytail: 1-shot per click (no auto-repeat). Cooldown debounces clicks
    // faster than 1 frame so a single click doesn't Queue 60 edits.
    let hotbarSlot = 0;  // index into W.HOTBAR
    let lastClickFrame = -1;

    canvas.addEventListener('mousedown', (e) => {
        if (!mouseLocked) return;
        // ponytail: debounch by frame counter — same-frame repeats ignored.
        if (engine.frameCounter === lastClickFrame) return;
        lastClickFrame = engine.frameCounter;
        if (e.button === 0) {
            // Left click: break.
            const ok = engine.breakBlock();
            if (ok) console.log(`[break] OK @ f${engine.frameCounter}`);
            else console.log(`[break] fail @ f${engine.frameCounter}: raycast=${!!engine.raycastVoxel()} mirror=${engine.cpuVoxels.size} inFlight=${engine.pendingReadbacks.size}`);
        } else if (e.button === 2) {
            // Right click: place current hotbar block.
            const ok = engine.placeBlock(W.HOTBAR[hotbarSlot]);
            if (ok) console.log(`[place ${W.HOTBAR[hotbarSlot]}] OK @ f${engine.frameCounter}`);
            else console.log(`[place] fail @ f${engine.frameCounter}: raycast=${!!engine.raycastVoxel()} mirror=${engine.cpuVoxels.size} inFlight=${engine.pendingReadbacks.size}`);
        }
    });

    // Right-click would open context menu; suppress while pointer locked.
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    // Hotbar: number keys 1..N select slot. Handled in keydown above (this
    // listener is only here for the hotbar; kept separate for clarity).
    document.addEventListener('keydown', (e) => {
        if (e.code.startsWith('Digit')) {
            const n = parseInt(e.code.slice(5), 10);
            if (n >= 1 && n <= W.HOTBAR.length) {
                hotbarSlot = n - 1;
            }
        }
    });

    window.addEventListener('resize', () => {
        canvas.width = Math.floor(window.innerWidth * dpr);
        canvas.height = Math.floor(window.innerHeight * dpr);
    });

    function translateInput(): C.InputState {
        // Vanilla MC creative-fly mapping: Space=up, Shift=down. Sprint moved
        // to Ctrl (vanilla walk-sprint). bug_hunt_14 caveat: Ctrl+W guard is
        // theater in Chrome --app (OS closes window regardless); accept risk
        // until native window ships.
        return {
            fwd:    keysDown.has('KeyW'),
            back:   keysDown.has('KeyS'),
            left:   keysDown.has('KeyA'),
            right:  keysDown.has('KeyD'),
            up:     keysDown.has('Space'),
            down:   keysDown.has('ShiftLeft') || keysDown.has('ShiftRight'),
            sprint: keysDown.has('ControlLeft') || keysDown.has('ControlRight'),
        };
    }

    // Convert yaw to 8-point compass heading. yaw=0 → looking -Z = "North (-Z)";
    // yaw=π/2 → looking +X = "East (+X)".
    function compass(yaw: number): string {
        // Normalize to [0, 2π).
        const a = ((yaw % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
        const dirs = [
            'N (-Z)', 'NE (-Z+X)', 'E (+X)', 'SE (+Z+X)',
            'S (+Z)', 'SW (+Z-X)', 'W (-X)', 'NW (-Z-X)',
        ];
        const idx = Math.round(a / (Math.PI / 4)) & 7;
        return dirs[idx];
    }

    // ---- Frame loop ----
    let lastT = performance.now();
    // FPS over rolling 1-second window.
    const frameTimes: number[] = [];  // ms per frame, most recent last
    let fps = 0;
    function updateFps(now: number): void {
        const dt = now - lastT;
        frameTimes.push(dt);
        // Trim entries older than 1000ms (sum from oldest until exceeding 1s).
        let sum = 0;
        let startIdx = 0;
        for (let i = frameTimes.length - 1; i >= 0; i--) {
            sum += frameTimes[i];
            if (sum > 1000) { startIdx = i + 1; break; }
        }
        if (startIdx > 0) frameTimes.splice(0, startIdx);
        if (frameTimes.length > 0) {
            let total = 0;
            for (const ft of frameTimes) total += ft;
            fps = Math.round(1000 * frameTimes.length / total);
        }
    }

    // Frame-time percentiles (1% low = worst 1% of frames). Capped FPS hides
    // perf changes; 1% low surfaces stutter. Update each frame.
    let frameMsAvg = 0;
    let frameMsP1 = 0;     // 1% low (worst 99th percentile frame time)
    let frameMsMedian = 0;
    function updateFrameMs(): void {
        if (frameTimes.length === 0) return;
        const sorted = frameTimes.slice().sort((a, b) => a - b);
        const last = sorted[sorted.length - 1];
        frameMsAvg = last;  // most recent frame
        const p1Idx = Math.floor(sorted.length * 0.99);
        frameMsP1 = sorted[Math.min(p1Idx, sorted.length - 1)];
        const medIdx = Math.floor(sorted.length / 2);
        frameMsMedian = sorted[medIdx];
    }

    function loop(now: number): void {
        const dt = Math.min(0.1, (now - lastT) / 1000);
        updateFps(now);
        updateFrameMs();
        lastT = now;

        // Drive engine every frame — GPU chunk gen + mesh happens here even
        // while loader is visible (player isn't controlling camera yet).
        camera.step(translateInput(), dt);
        engine.renderFrame();

        if (!spawnResolved) {
            // Update loader progress = % of inner-core chunks meshed (full cube
            // is too slow to wait for — ponytail: spawn on small core, outer
            // chunks fill in after player drops).
            const target = engine.spawnTargetInnerCore();
            const meshed = engine.countState(W.CS_MESHED) + engine.countState(W.CS_DIRTY);
            const pct = target > 0 ? Math.min(100, Math.floor((meshed / target) * 100)) : 0;
            loaderFill.style.width = pct + '%';
            if (pct >= 100) {
                const n = engine.cpuVoxels.size;
                const inflight = engine.pendingReadbacks.size;
                loaderFill.style.background = '#6cc';
                loaderStatus.textContent =
                    `${meshed}/${target} chunks · mirror ${n}${inflight ? ` (${inflight} in-flight)` : ''}`;
            } else {
                loaderStatus.textContent =
                    `${meshed}/${target} chunks meshed · ${pct}%`;
            }

            // Spawn as soon as inner core is meshed + CPU mirror has any solid.
            if (meshed >= target) {
                // bug_hunt_23: try heightmap SSBO fast-path first (1KB/chunk
                // readback). Falls back to voxel mirror if heightmap empty.
                const spawnYHM = engine.findSpawnYFromHeightmap(camera.pos[0], camera.pos[2], 2);
                const spawnY = spawnYHM ?? engine.findSpawnY(camera.pos[0], camera.pos[2], 2);
                if (spawnY !== null) {
                    // +1 = stand on top of highest block (eye at top-block Y + 1).
                    camera.pos = [camera.pos[0], spawnY + 1, camera.pos[2]];
                    spawnResolved = true;
                    engine.playerSpawned = true;  // CubicChunks borrow: anchor Y to player now
                    loader.classList.add('hidden');
                    console.log(`[spawn] resolved y=${spawnY + 1}, ${meshed} chunks ready${spawnYHM !== null ? ' [heightmap]' : ' [voxel mirror]'}`);
                }
            }
        }

        if (f3Visible) {
            const f = camera.forward();
            const pc: [number, number, number] = [
                W.worldToChunk(camera.pos[0]),
                W.worldToChunk(camera.pos[1]),
                W.worldToChunk(camera.pos[2]),
            ];
            const p = engine.perf;
            const ms = (us: number) => (us / 1000).toFixed(2) + 'ms';
            const br = engine.benchReport();
            const lod = engine.countByLOD();
            // 144fps cap = 6.94ms budget. Show percentile frame time so
            // VSync doesn't hide perf changes. 1% low > 7ms = dropping frames.
            const budget = 6.94;
            const pct = (v: number, b: number) => v <= b ? `${v.toFixed(2)}ms` : `${v.toFixed(2)}ms!`;
            const visRatio = p.activeChunks > 0
                ? `${(100 * p.drawCalls / p.activeChunks).toFixed(0)}%`
                : '0%';
            f3.textContent =
                `mcgpu — f${engine.frameCounter}  ${fps} fps  ${pct(frameMsAvg, budget)} (med ${frameMsMedian.toFixed(2)}  1% ${frameMsP1.toFixed(2)})\n` +
                `xyz: ${camera.pos[0].toFixed(2)} / ${camera.pos[1].toFixed(2)} / ${camera.pos[2].toFixed(2)}\n` +
                `block: ${Math.floor(camera.pos[0])} / ${Math.floor(camera.pos[1])} / ${Math.floor(camera.pos[2])}\n` +
                `chunk: ${pc[0]} / ${pc[1]} / ${pc[2]}\n` +
                `facing: ${compass(camera.yaw)} (yaw ${(camera.yaw * 180 / Math.PI).toFixed(1)}°)\n` +
                `pitch: ${(camera.pitch * 180 / Math.PI).toFixed(1)}°\n` +
                `fwd: ${f[0].toFixed(3)} ${f[1].toFixed(3)} ${f[2].toFixed(3)}\n` +
                `chunks: total=${engine.cm.coordToHandle.size} active(MESHED/DIRTY)=${p.activeChunks} visible=${p.drawCalls} (${visRatio} of active)\n` +
                `LOD0: pending(GEN/GENED)=${lod.dl0Pending} active=${lod.dl0Active}  LOD1: pending=${lod.dl1Pending} active=${lod.dl1Active}\n` +
                `dispatch: gen l0=${p.genLOD0} l1=${p.genLOD1}/${p.genLOD1Cap} (l0 pend ${p.lod0GenPending})  mesh l0=${p.meshLOD0} l1=${p.meshLOD1}/${p.meshLOD1Cap} (l0 pend ${p.lod0MeshPending})\n` +
                `gen this frame: ${p.genChunks}  mesh: ${p.meshChunks}\n` +
                `mirror: ${engine.cpuVoxels.size} cpu voxels (${engine.pendingReadbacks.size} readbacks in-flight)\n` +
                `draw: ${p.drawCalls} calls, ~${(p.drawVerts / 1000).toFixed(0)}k verts (cap)\n` +
                `cpu: ${ms(p.cpuFrameUs)} (alloc ${ms(p.allocUs)} jobL ${ms(p.jobListUs)} up ${ms(p.uploadUs)} bg ${ms(p.bindGroupUs)} ubo ${ms(p.uboUs)} enc ${ms(p.encodeUs)} sub ${ms(p.submitUs)})\n` +
                `bench: ${br.genPerSec} gen/s  ${br.meshPerSec} mesh/s  (total gen ${br.totalGen} mesh ${br.totalMesh}  ${(br.elapsedMs / 1000).toFixed(1)}s; B resets)\n` +
                `hotbar[${hotbarSlot}]: ${W.HOTBAR[hotbarSlot]}`;
        }

        requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);
}

main().catch((e) => {
    status.textContent = `Fatal: ${e}`;
    console.error(e);
});
