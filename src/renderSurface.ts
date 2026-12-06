export type RenderCanvas = HTMLCanvasElement | OffscreenCanvas;
export type RenderViewport = {
  width: number;
  height: number;
  pixelRatio: number;
};
/** CSS dimensions belong to the UI, while the backing canvas belongs to the renderer. */
export function createRenderSurface(
  canvas: RenderCanvas,
  viewport?: () => RenderViewport
) {
  const dimensions = () =>
    viewport?.() ?? {
      width: 'clientWidth' in canvas ? canvas.clientWidth : canvas.width,
      height: 'clientHeight' in canvas ? canvas.clientHeight : canvas.height,
      pixelRatio: globalThis.devicePixelRatio ?? 1,
    };
  return {
    get width() {
      return canvas.width;
    },
    set width(value: number) {
      canvas.width = value;
    },
    get height() {
      return canvas.height;
    },
    set height(value: number) {
      canvas.height = value;
    },
    get clientWidth() {
      return dimensions().width;
    },
    get clientHeight() {
      return dimensions().height;
    },
    get pixelRatio() {
      return dimensions().pixelRatio;
    },
  };
}
export type RenderSurface = ReturnType<typeof createRenderSurface>;
