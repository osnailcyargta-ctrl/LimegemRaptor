/* tslint:disable */
/* eslint-disable */

export class LimeEngine {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Parse a LimeScript program. Returns JSON:
     * { ok, errors: [{line, message}], config: {title, dimension, width, height, background} }
     */
    load_script(src: string): string;
    constructor(width: number, height: number);
    /**
     * Queue an input key (e.g. "jump", "mouse") for the next tick.
     */
    press_key(key: string): void;
    restart(): void;
    start(): void;
    state(): string;
    /**
     * Advance the simulation. input_json:
     * { "axes": [x, y], "pressed": ["jump", ...], "down": ["up", ...],
     *   "mouse": {"x": 0, "y": 0, "down": false} }
     * Returns the full game state as JSON.
     */
    tick(dt_ms: number, input_json: string): string;
    static version(): string;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_limeengine_free: (a: number, b: number) => void;
    readonly limeengine_load_script: (a: number, b: number, c: number) => [number, number];
    readonly limeengine_new: (a: number, b: number) => number;
    readonly limeengine_press_key: (a: number, b: number, c: number) => void;
    readonly limeengine_restart: (a: number) => void;
    readonly limeengine_start: (a: number) => void;
    readonly limeengine_state: (a: number) => [number, number];
    readonly limeengine_tick: (a: number, b: number, c: number, d: number) => [number, number];
    readonly limeengine_version: () => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
