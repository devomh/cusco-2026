// Walking with two thumbs: the left one pushes a stick, the right one turns the head.

const REACH = 48; // pixels from the middle of the stick for a full walking pace; twice as far is running
const DEAD = 0.12; // a resting thumb does not walk
const TURN = 0.0055; // radians per pixel

export class Thumbs {
  /** Direction of the stick, and how hard it is pushed: 1 is walking, 2 running, 0 let go. */
  right = 0;
  forward = 0;
  push = 0;
  private walking: { id: number; x: number; y: number } | null = null;
  private looking: { id: number; x: number; y: number } | null = null;
  private readonly stick: HTMLElement;

  constructor(view: HTMLElement, stick: HTMLElement, look: (yaw: number, pitch: number) => void) {
    this.stick = stick;
    const steers = (e: PointerEvent) => e.pointerType !== "mouse" || !view.requestPointerLock; // tablets with a mouse cannot capture it
    view.addEventListener("pointerdown", (e) => {
      if (!steers(e)) return;
      const finger = { id: e.pointerId, x: e.clientX, y: e.clientY };
      if (e.pointerType !== "mouse" && e.clientX < innerWidth * 0.45) {
        if (this.walking) return;
        this.walking = finger;
        stick.style.left = `${e.clientX}px`;
        stick.style.top = `${e.clientY}px`;
        stick.classList.add("held");
      } else if (!this.looking) this.looking = finger;
      view.setPointerCapture(e.pointerId);
    });
    view.addEventListener("pointermove", (e) => {
      if (e.pointerId === this.walking?.id) this.steer(e.clientX - this.walking.x, e.clientY - this.walking.y);
      if (e.pointerId === this.looking?.id) {
        look((e.clientX - this.looking.x) * TURN, (e.clientY - this.looking.y) * TURN);
        this.looking.x = e.clientX;
        this.looking.y = e.clientY;
      }
    });
    const lift = (e: PointerEvent) => {
      if (e.pointerId === this.looking?.id) this.looking = null;
      if (e.pointerId !== this.walking?.id) return;
      this.walking = null;
      this.steer(0, 0);
      stick.classList.remove("held");
      stick.removeAttribute("style");
    };
    view.addEventListener("pointerup", lift);
    view.addEventListener("pointercancel", lift);
  }

  private steer(x: number, y: number) {
    const far = Math.hypot(x, y) / REACH;
    this.push = far < DEAD ? 0 : Math.min(2, far);
    this.right = far ? x / REACH / far : 0;
    this.forward = far ? -y / REACH / far : 0;
    const shown = Math.min(1.3, far) * REACH;
    this.stick.style.setProperty("--x", `${this.right * shown}px`);
    this.stick.style.setProperty("--y", `${-this.forward * shown}px`);
    this.stick.classList.toggle("running", this.push > 1.3);
  }
}
