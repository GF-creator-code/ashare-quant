/* ═══════════════════════════════════════════════════════════════
   格式化工具 — 百分比统一使用 Intl.NumberFormat
   ═══════════════════════════════════════════════════════════════
   约定: 后端返回的百分比均为小数（0.05 = 5%），本模块以小数输入。
   个别字段后端直接返回百分数（0-100，如 suggested_pct / pct_of_portfolio），
   调用 formatPctPoints 处理。
   ═══════════════════════════════════════════════════════════════ */

const makePctFormatter = (digits: number) =>
  new Intl.NumberFormat('zh-CN', {
    style: 'percent',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

type Num = number | string | null | undefined;

/** 归一化为有限数字，非法输入返回 null */
function toFinite(value: Num): number | null {
  if (value == null || value === '') return null;
  const n = typeof value === 'number' ? value : Number(value);
  return Number.isFinite(n) ? n : null;
}

/** 小数 → 百分比字符串，如 0.053 → "5.3%"（输入为小数，来自 API） */
export function formatPct(value: Num, digits = 1): string {
  const n = toFinite(value);
  if (n == null) return '-';
  return makePctFormatter(digits).format(n);
}

/** 百分数（0-100）→ 百分比字符串，如 12.5 → "12.5%" */
export function formatPctPoints(value: Num, digits = 1): string {
  const n = toFinite(value);
  if (n == null) return '-';
  return makePctFormatter(digits).format(n / 100);
}

/** 金额格式化，如 1234567 → "¥1,234,567" */
export function formatMoney(value: Num): string {
  const n = toFinite(value);
  if (n == null) return '-';
  return `¥${Math.round(n).toLocaleString('zh-CN')}`;
}

/** 带符号金额，如 +¥1,234 / -¥5,678 */
export function formatSignedMoney(value: Num): string {
  const n = toFinite(value);
  if (n == null) return '-';
  const sign = n > 0 ? '+' : '';
  return `${sign}${formatMoney(n)}`;
}

/**
 * 股数格式化 — 区分股(1股) 与 手(1手=100股)。
 * 注意: 后端 suggested_shares / shares 字段均为股数。
 */
export function formatShares(shares: Num): string {
  const n = toFinite(shares);
  if (n == null) return '-';
  const lots = n / 100;
  if (Number.isInteger(lots) && lots > 0) {
    return `${n.toLocaleString('zh-CN')} 股 (${lots} 手)`;
  }
  const wholeLots = Math.floor(lots);
  const remainder = n % 100;
  if (wholeLots > 0) {
    return `${n.toLocaleString('zh-CN')} 股 (${wholeLots} 手 + ${remainder} 股)`;
  }
  return `${n.toLocaleString('zh-CN')} 股`;
}

/** 科学计数/高精度数字格式化（IC 等），保留 4 位小数 */
export function formatNumber4(value: Num): string {
  const n = toFinite(value);
  if (n == null) return '-';
  return n.toFixed(4);
}
