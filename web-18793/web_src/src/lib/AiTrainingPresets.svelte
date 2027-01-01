<script lang="ts">
 import {onMount} from 'svelte';
 import {
  aiCoachState,
  initAiCoachStorage,
  setCoachMode,
  type CoachMode,
 } from './ai-coach-store.svelte';
 import type {GameOptions} from './map-types';
 import {
  getActiveModelSummary,
  isArkos20Backend,
  isGpuLocked,
  subscribeBackendMeta,
  type ActiveModelSummary,
  type RuntimeHealthMetadata,
 } from './room-options';
 import {locale, t} from './i18n';

 export interface AiTrainingPreset {
  id: string;
  title: string;
  badge: string;
  desc: string;
  botPolicy: 'python-ppo' | 'python-heuristic';
  botCompute: 'gpu' | 'cpu';
  botBudget: 'low' | 'medium' | 'high' | 'max' | 'ultra';
  options: GameOptions;
 }

 const BGA_10_POOL = ['0', 'A', '1a', '2a', '3a', '4a', '5a', '6a', '7a', '8a'];

 const BASE_PRESETS: AiTrainingPreset[] = [
  {
   id: 'marine-draft-coach',
   title: '🎯 2P 海洋轮抽 · 教练陪练',
   badge: 'Arkos 1.8 · CPU',
   desc: 'Map 0 双人海洋轮抽开局，即刻开练。',
   botPolicy: 'python-ppo',
   botCompute: 'cpu',
   botBudget: 'low',
   options: {
    playMode: 'early-access',
    rulesProfile: 'bga',
    ruleset: 'marine',
    peaceful: false,
    actionCards: 'draft',
    mapMode: 'chosen',
    maps: ['0', '0'],
    mapPool: BGA_10_POOL,
    allowDuplicateMaps: false,
   },
  },
  {
   id: 'bga-10-pool',
   title: '🧭 BGA 10 图池 · 异图专项',
   badge: '10 图随机 · CPU',
   desc: '从 0/A/1a–8a 随机抽取异图，专练地图适应。',
   botPolicy: 'python-ppo',
   botCompute: 'cpu',
   botBudget: 'low',
   options: {
    playMode: 'early-access',
    rulesProfile: 'bga',
    ruleset: 'marine',
    peaceful: false,
    actionCards: 'draft',
    mapMode: 'random',
    maps: ['0', '0'],
    mapPool: BGA_10_POOL,
    allowDuplicateMaps: false,
   },
  },
  {
   id: 'base-friendly',
   title: '🌱 基础版上手 · 温和陪练',
   badge: 'Greedy · CPU',
   desc: 'Map A 基础五张行动卡，启发式对手平稳陪练。',
   botPolicy: 'python-heuristic',
   botCompute: 'cpu',
   botBudget: 'low',
   options: {
    playMode: 'early-access',
    rulesProfile: 'bga',
    ruleset: 'base',
    peaceful: false,
    actionCards: 'base',
    mapMode: 'chosen',
    maps: ['A', 'A'],
    mapPool: ['0', 'A'],
    allowDuplicateMaps: true,
   },
  },
 ];

 const coachModes = $derived<{value: CoachMode; label: string; title: string}[]>([
  {value: 'winrate', label: t($locale, '📈 胜率评测', '📈 Winrate'), title: t($locale, '无剧透模式：隐藏下步推荐与徽章，走完每步自动评估胜率变化', 'Spoiler-free mode: hides next-move hints and evaluates winrate delta after each move')},
  {value: 'coach', label: t($locale, '随行教练', 'Live Coach'), title: t($locale, '每步自动获取 AI 推荐与即时反馈', 'Auto-fetch AI recommendations and instant feedback every move')},
  {value: 'ondemand', label: t($locale, '按需点拨', 'On Demand'), title: t($locale, '默认静默，需要思路时手动点击获取提示', 'Quiet by default; click to request hints when needed')},
  {value: 'exam', label: t($locale, '实战考核', 'Exam'), title: t($locale, '对局中隐藏提示与胜率，终局后解锁完整复盘', 'Hides hints and winrate during play; unlocks full review after game end')},
 ]);

 let {
  disabled = false,
  busyPresetId = null,
  modelSummary = null,
  onselect = (_preset: AiTrainingPreset) => {},
 }: {
  disabled?: boolean;
  busyPresetId?: string | null;
  modelSummary?: ActiveModelSummary | null;
  onselect?: (preset: AiTrainingPreset) => void;
 } = $props();

 let localMeta = $state<RuntimeHealthMetadata | null>(null);
 const presetModelSummary = $derived(
  getActiveModelSummary(localMeta, 2, BASE_PRESETS[0].options),
 );
 const derivedSummary = $derived(presetModelSummary ?? modelSummary);
 const arkos20Ready = $derived(
  presetModelSummary.isArkos20 || isArkos20Backend(localMeta),
 );
 const gpuLocked = $derived(isGpuLocked(localMeta));
 const useGpuPreset = $derived(arkos20Ready && !gpuLocked);
 const presets = $derived(
  BASE_PRESETS.map(p =>
   p.id === 'marine-draft-coach'
    ? {
       ...p,
       title: t($locale, '🎯 2P 海洋轮抽 · 教练陪练', '🎯 2P Marine Draft · AI Coach'),
       botCompute: (useGpuPreset ? 'gpu' : 'cpu') as 'gpu' | 'cpu',
       botBudget: (useGpuPreset ? 'high' : 'low') as 'high' | 'low',
       badge: arkos20Ready
        ? useGpuPreset
          ? 'Arkos 2.2 1.80B · GPU'
          : 'Arkos 2.2 1.80B · CPU'
        : 'Arkos 1.8 · CPU',
       desc: arkos20Ready
        ? useGpuPreset
          ? t($locale, 'Map 0 双人海洋轮抽 · 1.80B + v10-Fast（~0.2–0.6s/步）。', 'Map 0 2P Marine Draft · 1.80B + v10-Fast (~0.2–0.6s/move).')
          : t($locale, 'Map 0 双人海洋轮抽 · 训练占卡中，自动纯 CPU 0-sim 直出。', 'Map 0 2P Marine Draft · GPU busy; auto CPU 0-sim instant play.')
        : t($locale, p.desc, 'Map 0 2P Marine Draft quick start.'),
      }
    : p.id === 'bga-10-pool'
      ? {
         ...p,
         title: t($locale, '🧭 BGA 10 图池 · 异图专项', '🧭 BGA 10-Map Pool · Asymmetric'),
         botCompute: (useGpuPreset ? 'gpu' : 'cpu') as 'gpu' | 'cpu',
         botBudget: (useGpuPreset ? 'high' : 'low') as 'high' | 'low',
         badge: arkos20Ready
          ? useGpuPreset
            ? 'Arkos 2.2 1.80B · GPU'
            : 'Arkos 2.2 1.80B · CPU'
          : t($locale, '10 图随机 · CPU', '10 Maps · CPU'),
         desc: arkos20Ready
          ? useGpuPreset
            ? t($locale, '从 0/A/1a–8a 抽异图 · 1.80B + v10-Fast 专练地图适应。', 'Random maps from 0/A/1a–8a · 1.80B + v10-Fast map adaptation drill.')
            : t($locale, '从 0/A/1a–8a 抽异图 · 训练占卡中，自动纯 CPU 0-sim 直出。', 'Random maps from 0/A/1a–8a · GPU busy; auto CPU 0-sim.')
          : t($locale, p.desc, 'Random asymmetric maps from 0/A/1a–8a.'),
        }
      : {
         ...p,
         title: t($locale, '🌱 基础版上手 · 温和陪练', '🌱 Base Game · Friendly Practice'),
         desc: t($locale, p.desc, 'Map A with Base 5 action cards against heuristic bot.'),
        },
  ),
 );

 const activeModelLabel = $derived(
  derivedSummary.isArkos20
   ? t($locale, `2P 海洋轮抽预设：${derivedSummary.modelLabel}`, `2P Marine Draft: ${derivedSummary.modelLabel}`)
   : t($locale, `2P 预设：${derivedSummary.badgeText || derivedSummary.modelLabel}`, `2P Preset: ${derivedSummary.badgeText || derivedSummary.modelLabel}`),
 );
 const activeModelTitle = $derived(
  `${derivedSummary.modelLabel} · ${derivedSummary.searchLabel}`,
 );

 onMount(() => {
  initAiCoachStorage();
  return subscribeBackendMeta(
   meta => {
    localMeta = meta;
   },
   {forceImmediate: true},
  );
 });

 function handleLaunch(preset: AiTrainingPreset) {
  if (disabled) return;
  onselect(preset);
 }
</script>

<section class="ai-presets-bar" aria-label={t($locale, '一键 AI 对弈开练', 'Quick AI Training Presets')} data-testid="ai-training-presets">
 <div class="ai-presets-head">
  <div class="ai-presets-title">
   <strong>{t($locale, '一键 AI 对弈开练', 'Quick AI Practice')}</strong>
   <span class="active-model-pill" class:arkos20={derivedSummary.isArkos20} title={activeModelTitle} data-testid="active-model-badge">{activeModelLabel}</span>
   <small data-testid="presets-compute-note">
    {#if gpuLocked}
     {t($locale, `⚠️ 训练占用 GPU${localMeta?.gpuLockInfo?.desc ? `（${localMeta.gpuLockInfo.desc}）` : ''} · 已自动默认纯 CPU（low）避免撞卡`, `⚠️ GPU busy with training${localMeta?.gpuLockInfo?.desc ? ` (${localMeta.gpuLockInfo.desc})` : ''} · defaulting to CPU (low)`)}
    {:else if useGpuPreset}
     {t($locale, 'Arkos 2.2 预设默认 GPU boost（high · v10-Fast）· 建房并自动开局', 'Arkos 2.2 presets default to GPU boost (high · v10-Fast) · auto-creates & starts')}
    {:else}
     {t($locale, '纯 CPU 默认（low）· 建房并自动开局', 'CPU default (low) · auto-creates & starts')}
    {/if}
   </small>
  </div>
  <div class="coach-mode-group" role="group" aria-label={t($locale, '教学模式', 'Coach Mode')}>
   <span class="coach-mode-label">{t($locale, '教学模式', 'Coach Mode')}</span>
   <div class="coach-mode-segments">
    {#each coachModes as mode (mode.value)}
     <button
      type="button"
      title={mode.title}
      data-testid={`coach-mode-${mode.value}`}
      aria-pressed={aiCoachState.coachMode === mode.value}
      onclick={() => setCoachMode(mode.value)}
     >{mode.label}</button>
    {/each}
   </div>
  </div>
 </div>

 <div class="ai-presets-grid">
  {#each presets as preset (preset.id)}
   <button
    type="button"
    class="ai-preset-card"
    data-testid={`preset-${preset.id}`}
    disabled={disabled}
    onclick={() => handleLaunch(preset)}
   >
    <div class="preset-top">
     <span class="preset-title">{preset.title}</span>
     <span class="preset-badge">{preset.badge}</span>
    </div>
    <p>{preset.desc}</p>
    <span class="preset-cta">{busyPresetId === preset.id ? t($locale, '正在开局…', 'Starting…') : t($locale, '立即开练 →', 'Start Now →')}</span>
   </button>
  {/each}

  <a
   href="/exercises"
   class="ai-preset-card preset-link"
   data-testid="preset-tactical-exercises"
  >
   <div class="preset-top">
    <span class="preset-title">{t($locale, '🧩 规则结算演练场 (94 题)', '🧩 Rules Sandbox (94 Drills)')}</span>
    <span class="preset-badge badge-muted">{t($locale, 'Go 规则沙盒', 'Go Sandbox')}</span>
   </div>
   <p>{t($locale, '逐题演练建造、安置、协会与海洋连锁结算规则（纯 Go 沙盒，不含 AI 对弈）。', 'Practice build, placement, association, and Marine Worlds triggers step by step.')}</p>
   <span class="preset-cta">{t($locale, '进入演练场 →', 'Open Drills →')}</span>
  </a>
 </div>
</section>

<style>
 .ai-presets-bar{background:#fffdf6;border:1px solid #dce1d6;border-radius:14px;padding:16px 18px;box-shadow:0 3px 14px #284e3410;margin-bottom:20px;color:#29453d;box-sizing:border-box}
 .ai-presets-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:13px}
 .ai-presets-title{display:flex;flex-wrap:wrap;align-items:center;gap:8px;min-width:0}
 .ai-presets-title strong{font-size:14px;font-weight:650;color:#29453d}
 .active-model-pill{font-size:10px;font-weight:600;padding:2px 8px;border-radius:20px;border:1px solid #b4ceb0;background:#eaf3e8;color:#276b57;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .active-model-pill.arkos20{border-color:#5b9c7b;background:#d8ede0;color:#1b543c}
 .ai-presets-title small{font-size:11px;color:#738178}
 .coach-mode-group{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
 .coach-mode-label{font-size:11px;font-weight:600;color:#53665c}
 .coach-mode-segments{display:flex;gap:4px;flex-wrap:wrap}
 .coach-mode-segments button{font:inherit;font-size:11px;font-weight:600;min-height:32px;padding:5px 10px;border-radius:7px;border:1px solid #d4dcce;background:#f4f5eb;color:#29453d;cursor:pointer;transition:background .15s;white-space:nowrap}
 .coach-mode-segments button:hover{background:#e7eee1}
 .coach-mode-segments button[aria-pressed=true]{background:#e1ecdc;color:#306546;border-color:#92b28a;box-shadow:inset 0 0 0 1px #bdd0b4}
 .ai-presets-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}
 .ai-preset-card{font:inherit;box-sizing:border-box;display:flex;flex-direction:column;gap:5px;text-align:left;padding:12px 13px;border-radius:10px;border:1px solid #d5ddce;background:#fafbf4;color:#29453d;cursor:pointer;text-decoration:none;transition:background .15s,border-color .15s;min-width:0}
 .ai-preset-card:hover:not(:disabled){background:#eef3e9;border-color:#92b28a}
 .ai-preset-card:disabled{opacity:.52;cursor:default}
 .preset-top{display:flex;align-items:flex-start;justify-content:space-between;gap:6px}
 .preset-title{font-size:12px;font-weight:650;line-height:1.35;color:#29453d}
 .preset-badge{flex-shrink:0;font-size:10px;font-weight:600;padding:2px 7px;border-radius:20px;background:#dbeadd;color:#276b57;white-space:nowrap}
 .preset-badge.badge-muted{background:#e6ece4;color:#476351}
 .ai-preset-card p{margin:0;font-size:11px;line-height:1.45;color:#738178;flex:1}
 .preset-cta{font-size:11px;font-weight:600;color:#276b57;text-align:right;margin-top:2px}
 @media(max-width:1180px){.ai-presets-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
 @media(max-width:600px){.ai-presets-bar{padding:13px 12px;max-width:100%}.active-model-pill{white-space:normal;border-radius:8px;line-height:1.35}.ai-presets-grid{grid-template-columns:minmax(0,1fr)}.coach-mode-group{width:100%;justify-content:space-between}.coach-mode-segments{width:100%;display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}.coach-mode-segments button{padding:6px 6px;min-height:36px}}
</style>
