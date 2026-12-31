import { base } from '$app/paths';
import { get, writable, type Writable } from 'svelte/store';
import { abilityNames, cardKindNames, conceptLabels } from './terminology';
import type { MapEffect } from './map-types';
import type { ReferenceCard } from './reference-types';

export type Locale = 'zh' | 'en';
export const LOCALE_STORAGE_KEY = 'arknova-locale';

const localeStore = writable<Locale>('zh');
export const enCommonStore = writable<Record<string, any> | null>(null);

let initialized = false;
let enCommonLoading: Promise<void> | null = null;

const isLocale = (value: unknown): value is Locale => value === 'zh' || value === 'en';

function applyDocumentLang(value: Locale): void {
  if (typeof document !== 'undefined') {
    document.documentElement.lang = value === 'en' ? 'en' : 'zh-CN';
  }
}

export function ensureEnCommonLoaded(): void {
  if (typeof window === 'undefined') return;
  if (get(enCommonStore) !== null || enCommonLoading) return;
  const url = `${base}/reference-materials/locales/en/common.json`;
  enCommonLoading = fetch(url)
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (data && typeof data === 'object') enCommonStore.set(data);
    })
    .catch(() => {})
    .finally(() => {
      enCommonLoading = null;
    });
}

export function setLocale(value: Locale): void {
  if (!isLocale(value)) return;
  localeStore.set(value);
  applyDocumentLang(value);
  if (value === 'en') ensureEnCommonLoaded();
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(LOCALE_STORAGE_KEY, value);
  } catch {
    /* ignore storage errors */
  }
}

export function getLocale(): Locale {
  return get(localeStore);
}

export const locale: Writable<Locale> = {
  subscribe: localeStore.subscribe,
  set: setLocale,
  update: (updater) => setLocale(updater(get(localeStore))),
};

export function initializeLocale(): void {
  if (typeof window === 'undefined' || initialized) return;
  initialized = true;
  let initial: Locale = 'zh';
  try {
    const param = new URLSearchParams(window.location.search).get('lang')?.toLowerCase();
    if (param === 'en' || param === 'en-us' || param === 'en-gb') {
      initial = 'en';
      window.localStorage.setItem(LOCALE_STORAGE_KEY, 'en');
    } else if (param === 'zh' || param === 'zh-cn') {
      initial = 'zh';
      window.localStorage.setItem(LOCALE_STORAGE_KEY, 'zh');
    } else {
      const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
      if (isLocale(saved)) initial = saved;
    }
  } catch {
    /* ignore storage errors */
  }
  localeStore.set(initial);
  applyDocumentLang(initial);
  if (initial === 'en') ensureEnCommonLoaded();
  window.addEventListener('storage', (event) => {
    if (event.key === LOCALE_STORAGE_KEY || event.key === null) {
      const next: Locale = isLocale(event.newValue) ? event.newValue : 'zh';
      localeStore.set(next);
      applyDocumentLang(next);
      if (next === 'en') ensureEnCommonLoaded();
    }
  });
}

export function t(loc: Locale, zh: string, en: string): string {
  return loc === 'en' ? en : zh;
}

export const abilityNamesEn: Record<string, string> = {
  sprint: 'Sprint',
  pack: 'Pack',
  hunter: 'Hunter',
  clever: 'Clever',
  inventive: 'Inventive',
  inventive_bear: 'Inventive: Bear',
  inventive_primary: 'Inventive: Primate',
  full_throated: 'Full-throated',
  jumping: 'Jumping',
  iconic_animal: 'Iconic Animal',
  sun_bathing: 'Sunbathing',
  pouch: 'Pouch',
  resistance: 'Resistance',
  assertion: 'Assertion',
  dominance: 'Dominance',
  digging: 'Digging',
  sponsor_magnet: 'Sponsor Magnet',
  flock_animal: 'Flock Animal',
  snapping_1: 'Snapping 1',
  snapping_2: 'Snapping 2',
  scavenging: 'Scavenging',
  posturing: 'Posturing',
  perception_4: 'Perception 4',
  determination: 'Determination',
  peacocking: 'Peacocking',
  petting_zoo_animal: 'Petting Zoo',
  venom: 'Venom',
  constriction: 'Constriction',
  pilfering_1: 'Pilfering 1',
  pilfering_2: 'Pilfering 2',
  hypnosis: 'Hypnosis',
  mark: 'Mark',
  trade: 'Trade',
  sea_animal_magnet: 'Sea Animal Magnet',
  helpful: 'Helpful',
  extra_shift: 'Extra Shift',
  glide: 'Glide',
  shark_attack: 'Shark Attack',
  cut_down: 'Cut Down',
  camouflage: 'Camouflage',
  scuba_dive: 'Scuba Dive',
  marketing: 'Marketing',
  adapt: 'Adapt',
  monkey_gang: 'Monkey Gang',
  symbiosis: 'Symbiosis',
  water_affinity: 'Water Affinity',
  reef_money: 'Gain Money',
  appeal: 'Gain Appeal',
  reputation: 'Gain Reputation',
  conservation_point: 'Gain Conservation',
  take_card_in_range: 'Take Card',
  boost_association: 'Boost: Association',
  action_association: 'Action: Association',
  multiplier_association: 'Multiplier: Association',
  boost_building: 'Boost: Build',
  action_building: 'Action: Build',
  multiplier_building: 'Multiplier: Build',
  boost_card: 'Boost: Cards',
  action_card: 'Action: Cards',
  multiplier_card: 'Multiplier: Cards',
  boost_cards: 'Boost: Cards',
  action_cards: 'Action: Cards',
  multiplier_cards: 'Multiplier: Cards',
  boost_animal: 'Boost: Animals',
  action_animal: 'Action: Animals',
  multiplier_animal: 'Multiplier: Animals',
  boost_sponsors: 'Boost: Sponsors',
  action_sponsors: 'Action: Sponsors',
  multiplier_sponsors: 'Multiplier: Sponsors',
};

export const conceptLabelsEn: Record<string, string> = {
  money: 'Money',
  appeal: 'Appeal',
  conservation: 'Conservation',
  reputation: 'Reputation',
  worker: 'Association Worker',
  x: 'X-token',
  x_tokens: 'X-token',
  enclosure: 'Standard Enclosure',
  petting_zoo: 'Petting Zoo',
  reptile_house: 'Reptile House',
  large_bird_aviary: 'Large Bird Aviary',
  kiosk: 'Kiosk',
  pavilion: 'Pavilion',
  aquarium: 'Aquarium',
  small_aquarium: 'Small Aquarium',
  large_aquarium: 'Large Aquarium',
  tunnel: 'Underwater Tunnel',
  pet: 'Petting Zoo',
  bear: 'Bear',
  bird: 'Bird',
  predator: 'Predator',
  herbivore: 'Herbivore',
  primate: 'Primate',
  reptile: 'Reptile',
  sea_animal: 'Sea Animal',
  science: 'Research',
  research: 'Research',
  africa: 'Africa',
  asia: 'Asia',
  europe: 'Europe',
  americas: 'Americas',
  australia: 'Australia',
  water: 'Water',
  rock: 'Rock',
  reef_dweller: 'Reef Dweller',
  animals: 'Animals',
  build: 'Build',
  cards: 'Cards',
  association: 'Association',
  sponsors: 'Sponsors',
  university: 'University',
  project: 'Conservation Project',
  partner: 'Partner Zoo',
  hand: 'Hand Limit University',
  science_rep: 'Science +2 Rep University',
  tag: 'Icon',
  upgraded: 'Upgrade Action',
  income: 'Income',
  discount: 'Animal Discount',
  draw: 'Draw',
  play: 'On Play',
  animal: 'On Animal',
  break: 'On Break',
  end: 'Endgame',
  money_5: '5 Money',
  money_10: '10 Money',
  x_1: '1 X-token',
  x_tokens_3: '3 X-tokens',
  reputation_2: '2 Reputation',
  clever_1: 'Clever 1',
  take_card_1: 'Take 1 Card',
  standard_enclosure_3: 'Free Size-3 Enclosure',
  draw_cards_3: 'Draw 3 in Rep Range',
  multiplier_1: 'Place 1 Multiplier',
  university_1: 'Take 1 University',
  partner_zoo_1: 'Take 1 Partner Zoo',
  marketing: 'Play Sponsor for Money',
  ignore_animal_requirements_3: 'Ignore 3 Animal Req.',
  base_project_requirement_icon_1: 'Base Project Wild Icon',
  extra_shift_1: 'Extra Shift 1',
  posturing_3: 'Posturing 3',
  adaptation_3: 'Adaptation 3',
  snap_and_hand_limit_1: 'Snap 1 & Hand Limit +1',
};

export const cardKindNamesEn: Record<string, string> = {
  animal: 'Animal',
  sponsor: 'Sponsor',
  project: 'Conservation Project',
  baseProject: 'Base Project',
  endgame: 'Final Scoring',
  action: 'Action Card',
};

export const mapNamesEn: Record<string, string> = {
  '0': 'Map 0',
  A: 'Map A',
  '1': 'Observation Tower',
  '1a': 'Observation Tower (Alt)',
  '2': 'Outdoor Areas',
  '2a': 'Outdoor Areas (Alt)',
  '3': 'Silver Lake',
  '3a': 'Silver Lake (Alt)',
  '4': 'Commercial Harbor',
  '4a': 'Commercial Harbor (Alt)',
  '5': 'Park Restaurant',
  '5a': 'Park Restaurant (Alt)',
  '6': 'Research Institute',
  '6a': 'Research Institute (Alt)',
  '7': 'Ice Cream Parlors',
  '7a': 'Ice Cream Parlors (Alt)',
  '8': 'Hollywood Hills',
  '8a': 'Hollywood Hills (Alt)',
  '9': 'Geographical Zoo',
  '10': 'Rescue Station',
  '11': 'Caves',
  '12': 'Artificial Intelligence',
  '13': 'Drawing Board',
  '14': 'Lagoon',
  T1: 'Tournament Map 1',
};

export function titleCaseSlug(raw: string): string {
  const cleaned = String(raw || '')
    .replaceAll('_', ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return '';
  if (cleaned === cleaned.toUpperCase() && /[A-Z]/.test(cleaned)) {
    const minor = new Set(['of', 'the', 'and', 'in', 'to', 'for', 'a', 'an', 'on', 'with', 'at', 'by', 'or']);
    return cleaned
      .toLowerCase()
      .split(' ')
      .map((w, idx) => (idx > 0 && minor.has(w) ? w : w.charAt(0).toUpperCase() + w.slice(1)))
      .join(' ');
  }
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

export function labelL(x: string, loc: Locale): string {
  if (!x) return '';
  if (loc === 'zh') {
    if (x.startsWith('animal:')) {
      const k = x.slice(7);
      return (conceptLabels[k] || k) + '大学';
    }
    return conceptLabels[x] || abilityNames[x] || x;
  }
  if (x.startsWith('animal:')) {
    const k = x.slice(7);
    return `${conceptLabelsEn[k] || k} University`;
  }
  return conceptLabelsEn[x] || abilityNamesEn[x] || titleCaseSlug(x);
}

export function kindNameL(kind: string, loc: Locale): string {
  if (loc === 'zh') return cardKindNames[kind] || kind;
  return cardKindNamesEn[kind] || titleCaseSlug(kind);
}

export function cardNameL(
  card: { id?: string; name?: string; nameEn?: string } | null | undefined,
  loc: Locale,
): string {
  if (!card) return '';
  if (loc === 'en') {
    const en = card.nameEn || card.name || card.id || '';
    return titleCaseSlug(en);
  }
  return card.name || card.nameEn || card.id || '';
}

export function mapNameL(
  map: { id: string; nameZh?: string; nameEn?: string } | string | null | undefined,
  loc: Locale,
): string {
  if (!map) return loc === 'en' ? 'Map 0' : '地图 0';
  if (typeof map === 'string') {
    const id = map || '0';
    return loc === 'en' ? mapNamesEn[id] || `Map ${id}` : `地图 ${id}`;
  }
  if (loc === 'en') {
    return mapNamesEn[map.id] || map.nameEn || `Map ${map.id}`;
  }
  return map.nameZh || `地图 ${map.id}`;
}

export function effectTextL(e: MapEffect, loc: Locale): string {
  if (loc === 'zh') {
    const zhNames: Record<string, string> = {
      money: '钱币',
      appeal: '魅力',
      conservation: '保护点数',
      reputation: '声望',
      x_tokens: 'X',
      standard_2: '2 格饲养区',
      kiosk: '贩售亭',
      reptile_house: '爬行馆',
      large_bird_aviary: '鸟禽馆',
      large_aquarium: '大水族馆',
    };
    switch (e.op) {
      case 'gain':
        return `${zhNames[e.resource || ''] || e.resource} +${e.count}`;
      case 'hire_worker':
        return `招募 ${e.count || 1} 名协会事务员`;
      case 'upgrade_action_card':
        return '升级行动卡';
      default:
        return '特殊地图奖励';
    }
  }
  const enNames: Record<string, string> = {
    money: 'Money',
    appeal: 'Appeal',
    conservation: 'Conservation',
    reputation: 'Reputation',
    x_tokens: 'X-token',
    standard_2: 'Size-2 Enclosure',
    kiosk: 'Kiosk',
    reptile_house: 'Reptile House',
    large_bird_aviary: 'Large Bird Aviary',
    large_aquarium: 'Large Aquarium',
  };
  switch (e.op) {
    case 'gain':
      return `+${e.count} ${enNames[e.resource || ''] || e.resource}`;
    case 'hire_worker':
      return `Hire ${e.count || 1} Association Worker`;
    case 'upgrade_action_card':
      return 'Upgrade Action Card';
    default:
      return 'Special Map Bonus';
  }
}

export function getEnCardRules(card: ReferenceCard, common: Record<string, any> | null): string[] | null {
  if (!common) return null;
  const f = (card.facts || {}) as Record<string, any>;
  if (card.kind === 'sponsor') {
    const sp = common.sponsors || {};
    const out: string[] = [];
    for (const k of [`s${card.id}_desc1`, `s${card.id}_desc2`, `s${card.id}_desc3`]) {
      if (sp[k]) out.push(String(sp[k]));
    }
    return out.length ? out : null;
  }
  return null;
}

const SERVER_PHRASE_MAP: [RegExp, string][] = [
  [/当前阶段不是主行动阶段/g, 'Not in main action phase'],
  [/当前不是你的回合/g, 'Not your turn'],
  [/需要至少 (\d+) 钱币（当前 (\d+)）/g, 'Requires at least $1 money (have $2)'],
  [/钱币不足/g, 'Not enough money'],
  [/需要行动强度至少 (\d+)/g, 'Requires action strength at least $1'],
  [/需要行动卡升级到 II 面/g, 'Requires upgraded (II) action card'],
  [/缺少合适的空饲养区或特殊馆/g, 'No eligible empty enclosure or special housing'],
  [/缺少合法的安置位置/g, 'No legal placement available'],
  [/声望范围不足/g, 'Outside reputation range'],
  [/手牌上限/g, 'Hand limit'],
  [/选择行动/g, 'Choose action'],
  [/确认本回合/g, 'Confirm turn'],
  [/结束本回合/g, 'End turn'],
  [/跳过本步/g, 'Skip'],
  [/跳过/g, 'Skip'],
  [/取消/g, 'Cancel'],
  [/放弃/g, 'Pass'],
  [/取 X 标记/g, 'Gain X-token'],
  [/拿取 X 标记/g, 'Gain X-token'],
  [/取X标记/g, 'Gain X-token'],
  [/拿钱并推进休息/g, 'Break for money'],
  [/推进休息/g, 'Advance break'],
  [/使用 (\d+) 枚? ?X 加强/g, 'Boost +$1X'],
  [/使用 (\d+) 个X加强/g, 'Boost +$1X'],
  [/弃牌加强/g, 'Discard boost'],
  [/升级行动卡/g, 'Upgrade action'],
  [/合作动物园/g, 'Partner Zoo'],
  [/协会事务员/g, 'Association Worker'],
  [/基础保护项目/g, 'Base Project'],
  [/保护项目/g, 'Conservation Project'],
  [/终局计分卡牌/g, 'Final Scoring'],
  [/标准饲养区/g, 'Standard Enclosure'],
  [/大水族馆/g, 'Large Aquarium'],
  [/小水族馆/g, 'Small Aquarium'],
  [/水族馆/g, 'Aquarium'],
  [/海底隧道/g, 'Underwater Tunnel'],
  [/鸟禽馆/g, 'Large Bird Aviary'],
  [/爬行馆/g, 'Reptile House'],
  [/萌宠园/g, 'Petting Zoo'],
  [/贩售亭/g, 'Kiosk'],
  [/休憩亭/g, 'Pavilion'],
  [/展示区第\s*(\d+)\s*槽/g, 'Display slot $1'],
  [/第\s*(\d+)\s*槽/g, 'Slot $1'],
  [/第\s*(\d+)\s*席/g, 'Seat $1'],
  [/第\s*(\d+)\s*回合/g, 'Turn $1'],
  [/回合\s*(\d+)/g, 'Turn $1'],
  [/(\d+)\s*格/g, 'Size-$1 '],
  [/获得\s*(\d+)\s*钱币/g, 'Gain $1 money'],
  [/获得\s*(\d+)\s*魅力/g, 'Gain $1 appeal'],
  [/获得\s*(\d+)\s*声望/g, 'Gain $1 reputation'],
  [/获得\s*(\d+)\s*保护点数/g, 'Gain $1 CP'],
  [/支付\s*(\d+)\s*钱币/g, 'Pay $1 money'],
  [/支持项目/g, 'Support project'],
  [/打出动物/g, 'Play animal'],
  [/打出赞助商/g, 'Play sponsor'],
  [/建造/g, 'Build'],
  [/动物/g, 'Animals'],
  [/卡牌/g, 'Cards'],
  [/协会/g, 'Association'],
  [/赞助商/g, 'Sponsors'],
  [/捐赠/g, 'Donate'],
  [/精选/g, 'Snap'],
  [/抽牌/g, 'Draw'],
  [/弃牌/g, 'Discard'],
  [/放归/g, 'Release'],
  [/轮抽/g, 'Draft'],
  [/休息/g, 'Break'],
  [/大学/g, 'University'],
  [/声望/g, 'Reputation'],
  [/魅力/g, 'Appeal'],
  [/保护点数/g, 'CP'],
  [/钱币/g, 'Money'],
  [/接近策略建议/g, 'Close to AI recommendation'],
  [/已选方案估值更高/g, 'Higher than AI baseline'],
  [/值得重点复盘/g, 'Key review moment'],
  [/可比较其他方案/g, 'Alternative worth comparing'],
  [/连接失败/g, 'Connection failed'],
  [/操作失败/g, 'Operation failed'],
  [/请求失败/g, 'Request failed'],
];

export function trServer(text: string | null | undefined, loc: Locale): string {
  const raw = String(text ?? '');
  if (!raw || loc === 'zh') return raw;
  let out = raw;
  for (const [pat, rep] of SERVER_PHRASE_MAP) {
    out = out.replace(pat, rep);
  }
  return out;
}
