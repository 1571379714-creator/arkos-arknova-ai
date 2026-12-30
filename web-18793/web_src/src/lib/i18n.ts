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
  enCommonLoading = fetch('/reference-materials/locales/en/common.json')
    .then(r => (r.ok ? r.json() : null))
    .then(data => {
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
  update: updater => setLocale(updater(get(localeStore))),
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
  window.addEventListener('storage', event => {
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

export const mapSummariesEn: Record<string, string> = {
  '0': 'Balanced beginner layout without a map-specific special ability.',
  A: 'Introductory layout with starting buildings and standard placement bonuses.',
  '1': 'Whenever a standard enclosure directly adjacent to the Observation Tower rock hex flips from empty to occupied, gain +2 Appeal.',
  '1a': 'Alternative layout. Whenever a standard enclosure directly adjacent to the Observation Tower rock hex flips from empty to occupied, gain +2 Appeal.',
  '2': 'Standard enclosures adjacent to the Outdoor Areas water hex have +2 effective enclosure capacity (build cost/size stays physical).',
  '2a': 'Alternative layout. Standard enclosures adjacent to the Outdoor Areas water hex have +2 effective enclosure capacity.',
  '3': '11 designated land spaces around Silver Lake grant a 2-money placement bonus when covered.',
  '3a': 'Alternative layout. 11 designated land spaces around Silver Lake grant a 2-money placement bonus when covered.',
  '4': 'Once connected, once per turn you may discard 1 zoo card from hand to gain 3 money.',
  '4a': 'Alternative layout. Once connected, once per turn you may discard 1 zoo card from hand to gain 3 money.',
  '5': 'During each break, gain 1 money for each covered hex adjacent to the Park Restaurant rock space. Project slot allows a free Reptile House or Large Bird Aviary.',
  '5a': 'Alternative layout. During each break, gain 1 money for each covered hex adjacent to the Park Restaurant rock space.',
  '6': 'Once connected, each time you play an Animal card you may ignore 1 icon/upgrade condition unit on its left side.',
  '6a': 'Alternative layout. Once connected, each time you play an Animal card you may ignore 1 icon/upgrade condition unit on its left side.',
  '7': '3 kiosk placement bonuses allow building free kiosks; once all 3 are covered, every kiosk gains +1 extra income during breaks. 4th project cube grants Pouch 2.',
  '7a': 'Alternative layout. 3 kiosk placement bonuses allow building free kiosks; once all 3 are covered, every kiosk gains +1 extra income during breaks.',
  '8': 'Covering each of the 3 H spaces reveals cards from the deck until a Sponsor card (added to hand). Covering all 3 reduces Sponsor play levels by 1.',
  '8a': 'Alternative layout. Covering each of the 3 H spaces reveals a Sponsor card; covering all 3 reduces Sponsor play levels by 1.',
  '9': 'Five 6-hex continent regions. Placing an animal touching a matching region lets you remove its marker for 1 of 5 bonuses (+1 CP on the last marker).',
  '10': '3 Rescue icons grant Digging 1 and let you rescue the discarded non-petting animal into up to 3 Rescue Station slots (icons count, no cost/enclosure/abilities).',
  '11': '3 Storage icons let you tuck hand cards into up to 3 slots (each gives 2 money income per break; retrievable anytime). Paired Partner+Uni milestones at 1+1, 2+2, 3+3.',
  '12': '4 map bonuses progressively mask action slot strengths 1, 2, 4, 5 up to base strengths 3/3/3/6/6.',
  '13': '40 land hexes split into 4 regions (10 each). Completing a region grants immediate + break income: Top +3 money, Right +2 Appeal, Bottom +1 Rep, Left Hunter 4.',
  '14': 'Each Association worker (including your starting worker during setup!) reveals cards from the deck until a Person Sponsor (added to hand). 4th project cube plays a Person Sponsor for free.',
  T1: 'Uncovering the first project cube permanently unlocks: once per turn, discard 1 hand card to boost an action strength by +1 (stacks with X-tokens).',
};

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

export function abilityNameL(key: string, loc: Locale): string {
  if (loc === 'zh') return abilityNames[key] || key;
  return abilityNamesEn[key] || titleCaseSlug(key);
}

export function kindNameL(kind: string, loc: Locale): string {
  if (loc === 'zh') return cardKindNames[kind] || kind;
  return cardKindNamesEn[kind] || titleCaseSlug(kind);
}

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

export function mapSummaryL(
  map: { id: string; mechanismSummaryZh?: string; mapSpecialAbility?: { summaryZh?: string } | null } | null | undefined,
  loc: Locale,
): string {
  if (!map) return '';
  if (loc === 'en') {
    return mapSummariesEn[map.id] || 'Uses the printed placement and development bonuses on this map.';
  }
  return map.mapSpecialAbility?.summaryZh || map.mechanismSummaryZh || '使用本地图印刷的覆盖与发展奖励。';
}

export function effectTextL(e: MapEffect, loc: Locale): string {
  if (loc === 'zh') {
    const zhNames: Record<string, string> = {
      money: '钱币', appeal: '魅力', conservation: '保护点数', reputation: '声望', x_tokens: 'X',
      standard_2: '2 格饲养区', kiosk: '贩售亭', reptile_house: '爬行馆', large_bird_aviary: '鸟禽馆', large_aquarium: '大水族馆',
    };
    switch (e.op) {
      case 'reveal_until_match': return e.filter?.personSponsor ? '寻找并获得1张人物赞助商' : '按规则翻牌并取得匹配牌';
      case 'gain': return `${zhNames[e.resource || ''] || e.resource} +${e.count}`;
      case 'hire_worker': return `招募 ${e.count || 1} 名协会事务员`;
      case 'upgrade_action_card': return '升级行动卡';
      case 'snap': return '精选展示区卡牌';
      case 'take_card': return '拿 1 张牌';
      case 'optional_build': return '免费建造' + (zhNames[e.definitionId || ''] || e.definitionId);
      case 'optional_choose_and_build': return '免费建造' + (e.choices || []).map(x => zhNames[x] || x).join('／');
      case 'optional_move_action_card': return `机灵 ${e.repeat || 1} 次`;
      case 'gain_partner_zoo': return '取得合作动物园';
      case 'gain_university': return '取得大学';
      case 'optional_play_sponsor': return e.moneyCost === 0 ? (e.filter?.personSponsor ? '免费打出 1 张人物赞助商' : '免费打出 1 张赞助商') : '按等级付钱打出赞助商';
      case 'optional_play_sponsor_for_money': return '按等级付钱打出赞助商';
      case 'optional_extra_action': return '额外行动';
      case 'optional_pouch_hand_cards': return `最多收纳 ${e.maximum} 张，每张 +${e.appealPerCard} 魅力`;
      case 'place_multiplier_token': return '放置双重标记';
      case 'remove_continent_area_marker': return '移除洲区标记并领奖';
      case 'optional_digging': return `刨挖 ${e.count || 1}${e.discardedCardMayBeRescued ? '，可救护弃掉的动物' : ''}`;
      case 'store_hand_card': return '储藏 1 张手牌';
      case 'return_association_worker': return '收回 1 名协会事务员';
      case 'optional_remove_empty_standard_enclosure': case 'sawing': case 'optional_sawing': return `拆迁 ${e.count || 1}`;
      case 'adaptation': case 'optional_adaptation': return `适应 ${e.count || 1}`;
      case 'take_display_cards': return '拿走展示区全部动物';
      case 'mask_next_action_strength': return '提升印刷行动强度';
      case 'mark_display_animal': case 'mark': return '标记 1 张展示区动物';
      case 'shark_attack': case 'optional_shark_attack': return `鲨鱼袭击 ${e.count || 1}`;
      case 'wave': case 'resolve_wave': return '执行 1 次冲浪补列';
      case 'unlock_map_ability': return '解锁每回合弃牌增强';
      case 'draw_final_scoring_cards': return `抽 ${e.count} 张终局计分卡牌`;
      case 'discard_final_scoring_cards': return `弃 ${e.count} 张终局计分卡牌`;
      default: return '特殊地图奖励';
    }
  }
  const enNames: Record<string, string> = {
    money: 'Money', appeal: 'Appeal', conservation: 'Conservation', reputation: 'Reputation', x_tokens: 'X-token',
    standard_2: 'Size-2 Enclosure', kiosk: 'Kiosk', reptile_house: 'Reptile House', large_bird_aviary: 'Large Bird Aviary', large_aquarium: 'Large Aquarium',
  };
  switch (e.op) {
    case 'reveal_until_match': return e.filter?.personSponsor ? 'Find & gain 1 Person Sponsor' : 'Reveal until matching card';
    case 'gain': return `+${e.count} ${enNames[e.resource || ''] || e.resource}`;
    case 'hire_worker': return `Hire ${e.count || 1} Association Worker`;
    case 'upgrade_action_card': return 'Upgrade Action Card';
    case 'snap': return 'Snap from Display';
    case 'take_card': return 'Take 1 Card';
    case 'optional_build': return `Free ${enNames[e.definitionId || ''] || e.definitionId}`;
    case 'optional_choose_and_build': return `Free ${(e.choices || []).map(x => enNames[x] || x).join(' / ')}`;
    case 'optional_move_action_card': return `Clever ${e.repeat || 1}`;
    case 'gain_partner_zoo': return 'Gain Partner Zoo';
    case 'gain_university': return 'Gain University';
    case 'optional_play_sponsor': return e.moneyCost === 0 ? (e.filter?.personSponsor ? 'Play 1 Person Sponsor for free' : 'Play 1 Sponsor for free') : 'Play Sponsor for money';
    case 'optional_play_sponsor_for_money': return 'Play Sponsor for money';
    case 'optional_extra_action': return 'Extra Action';
    case 'optional_pouch_hand_cards': return `Pouch up to ${e.maximum} (+${e.appealPerCard} Appeal each)`;
    case 'place_multiplier_token': return 'Place Multiplier Token';
    case 'remove_continent_area_marker': return 'Remove Continent Marker for bonus';
    case 'optional_digging': return `Digging ${e.count || 1}${e.discardedCardMayBeRescued ? ' (may rescue discarded animal)' : ''}`;
    case 'store_hand_card': return 'Store 1 Hand Card';
    case 'return_association_worker': return 'Return 1 Association Worker';
    case 'optional_remove_empty_standard_enclosure': case 'sawing': case 'optional_sawing': return `Cut Down ${e.count || 1}`;
    case 'adaptation': case 'optional_adaptation': return `Adapt ${e.count || 1}`;
    case 'take_display_cards': return 'Take all Animals in Display';
    case 'mask_next_action_strength': return 'Boost printed Action Slot strength';
    case 'mark_display_animal': case 'mark': return 'Mark 1 Display Animal';
    case 'shark_attack': case 'optional_shark_attack': return `Shark Attack ${e.count || 1}`;
    case 'wave': case 'resolve_wave': return 'Resolve Wave';
    case 'unlock_map_ability': return 'Unlock per-turn discard +1 boost';
    case 'draw_final_scoring_cards': return `Draw ${e.count} Final Scoring card(s)`;
    case 'discard_final_scoring_cards': return `Discard ${e.count} Final Scoring card(s)`;
    default: return 'Special Map Bonus';
  }
}

export function cardNumberLabelL(labelZh: string, loc: Locale): string {
  if (loc === 'zh') return labelZh;
  const map: Record<string, string> = {
    费用: 'Cost',
    印刷费用: 'Cost',
    魅力: 'Appeal',
    印刷魅力: 'Appeal',
    保护点数: 'Conservation',
    印刷保护点数: 'Conservation',
    声望: 'Reputation',
    印刷声望: 'Reputation',
    等级: 'Level',
    赞助商等级: 'Level',
    印刷等级: 'Level',
    饲养区: 'Enclosure',
    标准饲养区: 'Enclosure',
    印刷标准饲养区: 'Enclosure',
    分类尺寸: 'Size',
    '分类尺寸（不可普通安置）': 'Size (Special only)',
    左档保护点数: 'Left CP',
    中档保护点数: 'Mid CP',
    右档保护点数: 'Right CP',
    最高保护点数: 'Max CP',
  };
  return map[labelZh] || trServer(labelZh, loc);
}

export function formatEnCommonText(raw: string): string {
  return String(raw || '')
    .replace(/<br\s*\/?>/gi, ' ')
    .replace(/\*\*/g, '')
    .replace(/\{Appeal-([^}]+)\}/g, '$1 Appeal')
    .replace(/\{Appeal\}/g, 'Appeal')
    .replace(/\{Money-([^}]+)\}/g, '$1 Money')
    .replace(/\{Money\}/g, 'Money')
    .replace(/\{ConservationPoint-([^}]+)\}/g, '$1 Conservation')
    .replace(/\{ConservationPoint\}/g, 'Conservation')
    .replace(/\{Reputation-([^}]+)\}/g, '$1 Reputation')
    .replace(/\{Reputation\}/g, 'Reputation')
    .replace(/\{Slot-([^}]+)\}/g, 'Slot $1')
    .replace(/\{Size-([^}]+)\}/g, 'Size $1')
    .replace(/\{XToken\}/g, 'X')
    .replace(/\{MultiplierToken\}/g, 'Multiplier token')
    .replace(/\{SeaAnimalTag\}/g, 'Sea Animal')
    .replace(/\{ReptileTag\}/g, 'Reptile')
    .replace(/\{PrimateTag\}/g, 'Primate')
    .replace(/\{HerbivoreTag\}/g, 'Herbivore')
    .replace(/\{BirdTag\}/g, 'Bird')
    .replace(/\{PredatorTag\}/g, 'Predator')
    .replace(/\{ScienceIcon\}/g, 'Research')
    .replace(/\{Kiosk\}/g, 'Kiosk')
    .replace(/\{LargeBirdAviary\}/g, 'Large Bird Aviary')
    .replace(/\{Marketing\}/g, 'Marketing (play 1 Sponsor for Money equal to its level)')
    .replace(/\{([A-Za-z]+)ActionCard\}/g, '$1 Action card')
    .replace(/\{ActionCard\}/g, 'Action card')
    .replace(/\s+/g, ' ')
    .replace(/\s+([.,;:])/g, '$1')
    .trim();
}

export function getEnCardRules(card: ReferenceCard, common: Record<string, any> | null): string[] | null {
  if (!common) return null;
  const f = (card.facts || {}) as Record<string, any>;
  if (card.kind === 'animal') {
    const out: string[] = [];
    const ab = common.abilities || {};
    const fmtAb = (a: any, isReef: boolean): string => {
      const key = `${a.type}_description`;
      let tpl: string | undefined = ab[key];
      if (!tpl && a.type === 'snapping_1') tpl = ab.snapping_1_description;
      if (!tpl && a.type === 'snapping_2') tpl = ab.snapping_2_description;
      if (!tpl && a.type === 'perception_4') tpl = ab.perception_4_description;
      if (!tpl && a.type === 'pilfering_1') tpl = ab.pilfering_1_description;
      if (!tpl && a.type === 'pilfering_2') tpl = ab.pilfering_2_description;
      const prefix = isReef ? 'Reef Dweller · ' : '';
      const name = abilityNamesEn[a.type] || titleCaseSlug(a.type);
      const val = a.value;
      if (tpl) {
        let filled = tpl;
        if (val !== undefined) {
          const valStr = typeof val === 'string' ? labelL(val, 'en') : String(val);
          filled = filled.replace('{}', valStr).replace('{}', valStr);
        }
        return `${prefix}${name}${val !== undefined ? ' ' + (typeof val === 'string' ? labelL(val, 'en') : val) : ''}: ${formatEnCommonText(filled)}`;
      }
      return `${prefix}${name}${val !== undefined ? ' ' + val : ''}`;
    };
    for (const a of f.abilities || []) out.push(fmtAb(a, false));
    for (const a of f.reefDwellerEffects || []) out.push(fmtAb(a, true));
    return out;
  }
  if (card.kind === 'sponsor') {
    const sp = common.sponsors || {};
    const out: string[] = [];
    for (const k of [`s${card.id}_desc1`, `s${card.id}_desc2`, `s${card.id}_desc3`]) {
      if (sp[k]) out.push(formatEnCommonText(sp[k]));
    }
    return out.length ? out : null;
  }
  if (card.kind === 'project' || card.kind === 'baseProject') {
    const pr = common.project || {};
    const out: string[] = [];
    if (pr[`desc_${card.id}`]) out.push(formatEnCommonText(pr[`desc_${card.id}`]));
    if (Array.isArray(f.slots)) {
      const tiers = f.slots.map((s: any) => {
        const min = s.condition?.minimum ?? s.required;
        const cp = s.reward?.conservation ?? 0;
        const rep = s.reward?.reputation ?? 0;
        return `${min ? `${min}+ -> ` : ''}${cp} CP${rep ? ` + ${rep} Rep` : ''}`;
      });
      if (tiers.length) out.push(`Tiers: ${tiers.join(' | ')}`);
    }
    return out.length ? out : null;
  }
  if (card.kind === 'endgame') {
    const eg = common.endgame || {};
    const num = Number(String(card.id).replace(/^0+/, ''));
    const out: string[] = [];
    for (const k of [`desc${num}`, `desc${num}-1`, `desc${num}-2`, `desc${num}-3`, `desc${num}-4`]) {
      if (eg[k]) out.push(formatEnCommonText(eg[k]));
    }
    if (Array.isArray(f.scoring?.thresholds)) {
      out.push(
        'Thresholds: ' +
          f.scoring.thresholds.map((th: any) => `${th.minimum} -> ${th.conservation} CP`).join(' | '),
      );
    }
    return out.length ? out : null;
  }
  if (card.kind === 'action') {
    const ac = common.actions || {};
    const act = String(f.action || f.category || '');
    const v = Number(f.variant || 0);
    if (v > 0 && act) {
      const out: string[] = [];
      for (const k of [`${act}_${v}_white_1`, `${act}_${v}_white_2`, `${act}_${v}_white_3`, `${act}_${v}_blue_4`, `${act}_${v}_pink_4`]) {
        if (ac[k]) out.push(formatEnCommonText(ac[k]));
      }
      if (out.length) return out;
    }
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
  [/需要先升级(.+?)行动卡/g, 'Requires upgraded $1 action card'],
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
  [/升级(.+?)行动卡/g, 'Upgrade $1'],
  [/合作动物园/g, 'Partner Zoo'],
  [/协会事务员/g, 'Association Worker'],
  [/基础保护项目/g, 'Base Project'],
  [/保护项目/g, 'Conservation Project'],
  [/终局计分卡牌/g, 'Final Scoring'],
  [/终局计分/g, 'Final Scoring'],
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
  [/扩展手牌大学/g, 'Hand-Limit University'],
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
  [/食肉类?/g, 'Predator'],
  [/食草类?/g, 'Herbivore'],
  [/灵长类?/g, 'Primate'],
  [/爬行类?/g, 'Reptile'],
  [/海洋类?/g, 'Sea Animal'],
  [/鸟类/g, 'Bird'],
  [/熊类/g, 'Bear'],
  [/萌宠/g, 'Petting'],
  [/科研/g, 'Research'],
  [/非洲/g, 'Africa'],
  [/亚洲/g, 'Asia'],
  [/欧洲/g, 'Europe'],
  [/美洲/g, 'Americas'],
  [/澳洲/g, 'Australia'],
  [/水域/g, 'Water'],
  [/岩石/g, 'Rock'],
  [/一选/g, 'Best'],
  [/高光/g, 'Brilliant'],
  [/好手/g, 'Good'],
  [/缓手/g, 'Inaccuracy'],
  [/疑问手?/g, 'Mistake'],
  [/恶手/g, 'Blunder'],
  [/领先/g, 'Ahead'],
  [/落后/g, 'Behind'],
  [/均势/g, 'Even'],
  [/开局/g, 'Opening'],
  [/中局/g, 'Midgame'],
  [/终局/g, 'Endgame'],
  [/实战考核模式下禁用强制撤回/g, 'Force undo is disabled in Exam mode'],
  [/当前操作均可直接普通撤回，无需强制撤回/g, 'All current steps are already normally undoable; no force undo needed'],
  [/你尚无更早的已执行操作可撤回/g, 'You have no earlier executed action to undo'],
  [/当前已在开局初始局面，无更早步骤可撤回/g, 'Already at the opening state; no earlier step to undo'],
  [/当前已有一条待处理的强制撤回请求，请先等待处理或取消/g, 'A force-undo request is already pending'],
  [/当前已有待处理的强制撤回请求/g, 'A force-undo request is already pending'],
  [/当前没有待处理的强制撤回请求/g, 'No pending force-undo request'],
  [/强制撤回必须通过专用强制撤回流程执行/g, 'Force undo must go through the dedicated force-undo flow'],
  [/经全体真人对手同意，已强制撤回（跨过不可撤回节点），原记录保留并标记为已撤回。/g, 'All human opponents approved force undo across irreversible checkpoints; original log entries are marked undone.'],
  [/已强制撤回（跨过不可撤回节点），原记录保留并标记为已撤回。/g, 'Force-undone across irreversible checkpoints; original log entries are marked undone.'],
  [/全体真人对手已同意，已强制撤回 (\d+) 步至第 (\d+) 回合（事件 #(\d+)）/g, 'All human opponents approved: force-undone $1 step(s) to Turn $2 (Event #$3)'],
  [/已强制撤回 (\d+) 步至第 (\d+) 回合（事件 #(\d+)）/g, 'Force-undone $1 step(s) to Turn $2 (Event #$3)'],
  [/拒绝了 (.+?) 的强制撤回请求/g, 'rejected the force-undo request from $1'],
  [/取消了强制撤回请求/g, 'cancelled the force-undo request'],
  [/宗师统治/g, 'Grandmaster'],
  [/大师发挥/g, 'Masterful'],
  [/准大师级/g, 'Near-Master'],
  [/卓越表现/g, 'Outstanding'],
  [/优秀上乘/g, 'Excellent'],
  [/良好偏上/g, 'Strong'],
  [/稳中有亮/g, 'Above Average'],
  [/中规中矩/g, 'Average'],
  [/略有起伏/g, 'Slightly Below'],
  [/发挥偏低/g, 'Below Par'],
  [/严重失准/g, 'Poor'],
  [/彻底失控/g, 'Breakdown'],
  [/S\+ 需本局夺冠且 0 恶手/g, 'S+ requires winning with 0 blunders'],
  [/受终局实绩限制（相对均分 ([+-]?\d+) \/ 总分 (\d+)），评级上限为 ([A-Z][+-]?)/g, 'Capped at $3 by match result (margin $1 / score $2)'],
  [/本局使用过强制撤回/g, 'Force undo was used in this match'],
  [/连走\s*(\d+)\s*步/g, '$1-step sequence'],
  [/上一步/g, 'Last move'],
  [/连接失败/g, 'Connection failed'],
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
