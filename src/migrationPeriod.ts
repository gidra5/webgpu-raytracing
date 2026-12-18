/** Phases use stable pool indices. Drain a full cycle after the last motion,
 * even if the user changes the period or turns amortization off mid-cycle. */
export class MigrationPeriod {
  private period = 1;
  private next = 0;
  private remaining = 0;

  advance(requested: number, moved: boolean, reset: boolean) {
    if (reset) {
      this.next = this.remaining = 0;
      return 0;
    }
    const period = Math.min(16, Math.max(1, requested | 0));
    if (moved || (this.remaining && this.period !== period)) {
      if (period === 1 && !this.remaining) return 0;
      this.period = period;
      this.remaining = period;
    }
    if (!this.remaining) return 0;
    this.remaining--;
    const phase = this.next % this.period;
    this.next = (phase + 1) % this.period;
    return (this.period << 8) | (phase << 16);
  }
}
