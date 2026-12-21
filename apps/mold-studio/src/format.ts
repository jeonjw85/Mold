export const GIB = 1024 ** 3;
export const MIB = 1024 ** 2;
export const KIB = 1024;

export function fmtNum(n: number, decimals = 2): string {
  const abs = Math.abs(n);
  if (abs >= 1e18) return `${(n / 1e18).toFixed(decimals)}E`;
  if (abs >= 1e15) return `${(n / 1e15).toFixed(decimals)}P`;
  if (abs >= 1e12) return `${(n / 1e12).toFixed(decimals)}T`;
  if (abs >= 1e9) return `${(n / 1e9).toFixed(decimals)}B`;
  if (abs >= 1e6) return `${(n / 1e6).toFixed(decimals)}M`;
  if (abs >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return `${Math.round(n)}`;
}

export function fmtBytes(bytes: number): string {
  if (bytes >= GIB) return `${(bytes / GIB).toFixed(2)} GiB`;
  if (bytes >= MIB) return `${(bytes / MIB).toFixed(1)} MiB`;
  if (bytes >= KIB) return `${(bytes / KIB).toFixed(1)} KiB`;
  return `${Math.round(bytes)} B`;
}

export function fmtHours(hours: number): string {
  if (!Number.isFinite(hours)) return "—";
  if (hours >= 48) return `${(hours / 24).toFixed(1)}d`;
  if (hours >= 1) return `${hours.toFixed(1)}h`;
  return `${Math.max(1, Math.round(hours * 60))}m`;
}

export function fmtSeqLen(seq: number): string {
  return seq >= 1024 ? `${seq / 1024}K` : `${seq}`;
}
