<script lang="ts">
 import ReferenceArtwork from '$lib/ReferenceArtwork.svelte';
 import TableCard from '$lib/TableCard.svelte';
 import ActionFace from '$lib/ActionFace.svelte';
 import {visualStyle,initializeVisualStyle} from '$lib/visual-style';
 import VisualStyleSwitch from '$lib/VisualStyleSwitch.svelte';
 import CardArt from '$lib/CardArt.svelte';import ActionArt from '$lib/ActionArt.svelte';import CardRules from '$lib/CardRules.svelte';import CardHover from '$lib/CardHover.svelte';import {cardHover} from '$lib/card-hover';
 import {onMount} from 'svelte';import type {ReferenceDeck,ReferenceCard} from '$lib/reference-types';import {kindNames} from '$lib/reference-types';import {label} from '$lib/types';import '$lib/table-surface.css';import '../style.css';import './library.css';
 let deck:ReferenceDeck|null=null;let error='';let query='';let kind='all';let edition='all';let current:ReferenceCard|null=null;let showFacts=false;
 $: all=deck?[...deck.cards,...deck.actions]:[];
 $: editionCards=all.filter(c=>edition==='all'||c.set===edition);
 $: counts=Object.fromEntries(Object.keys(kindNames).filter(k=>k!=='action').map(k=>[k,editionCards.filter(c=>c.kind===k).length]));
 $: search=query.toLowerCase().trim();
 $: filtered=editionCards.filter(c=>(kind==='all'||c.kind===kind)&&(/^\d{3}$/.test(search)?c.id===search:[c.id,c.name,c.nameEn,...c.tags,...c.tags.map(label),...c.rules,...c.requirements].join(' ').toLowerCase().includes(search)));
 const symbol=(k:string)=>({animal:'♧',sponsor:'☀',project:'⚑',baseProject:'♧',endgame:'✦',action:'▤'}[k]||'◇');
 function actionKind(c:ReferenceCard){const facts=c.facts as Record<string,unknown>;return String(facts.action||facts.category||'cards')}
 function download(){if(!deck)return;const link=document.createElement('a');const u=URL.createObjectURL(new Blob([JSON.stringify(deck,null,2)],{type:'application/json'}));link.href=u;link.download='arknova-original-base-and-marine.json';link.click();URL.revokeObjectURL(u);}
 onMount(()=>{initializeVisualStyle();fetch('/api/reference').then(r=>{if(!r.ok)throw new Error('完整牌库正在准备，请稍后重试。');return r.json()}).then(x=>{deck=x}).catch(e=>error=e.message)});
</script>
<svelte:window on:keydown={e=>{if(e.key==='Escape')current=null}}/>
<svelte:head><title>方舟动物园 · 基础版与海洋世界牌库</title></svelte:head>
<header class="topbar"><a class="brand" href="/cards"><span class="brand-mark">A<span>✦</span></span><div>方舟动物园<small>ARK NOVA · ORIGINAL RULES REFERENCE</small></div></a><nav><a href="/exercises">实际结算练习</a><span class="build-badge">原版一一对应</span><button on:click={download} disabled={!deck}>下载完整对应卡组 ↓</button><a href="/setup">地图与开局</a><a href="/table">比赛界面适应预览 ↗</a><VisualStyleSwitch/></nav></header>
<main class="library-main"><div class="page-heading"><div><p class="eyebrow">ARK NOVA / MARINE WORLDS / RULES & TIMING</p><h1>从陆地到海洋，对应每张原牌。</h1><p class="subheading">保留原版牌号、数值、条件与机制。中文为独立规则说明，基础版、海洋世界及替换版本分别标识。</p></div><div class="room-stamp"><span>BASE GAME + MARINE WORLDS</span><strong>{deck?deck.cards.length:'—'} 条牌面记录</strong><small>含扩展替换版本 · 另有 {deck?deck.actions.length:'—'} 种行动卡</small></div></div>
 {#if error}<div class="error" role="alert">{error}</div>{/if}
 <section class="reference-boundary"><div><span class="boundary-icon">◎</span><div><b>完整卡池与完整自动结算，分别验收。</b><p>原创训练牌已撤除。此页提供原版卡组的对应数据和机制说明；已提供2–4人基础版与海洋世界对局；全部组合与BGA的一致性仍在核验。</p></div></div><span>不跳过效果<br/>不用简化牌顶替</span></section>
 <div class="edition-filter"><span>牌组</span><button class:chosen={edition==='all'} on:click={()=>edition='all'}>全部版本</button><button class:chosen={edition==='base'} on:click={()=>edition='base'}>基础版</button><button class:chosen={edition==='marine'} on:click={()=>edition='marine'}>海洋世界 ≋</button><button class:chosen={edition==='promo'} on:click={()=>edition='promo'}>推广卡</button><small>同牌号的新版会替换旧版，不重复洗入牌库。</small></div>
 <div class="collection-counts">{#each Object.entries(counts) as [k,n]}<button class:chosen={kind===k} on:click={()=>kind=kind===k?'all':k}><span>{symbol(k)}</span><strong>{n}</strong><small>{kindNames[k]}</small></button>{/each}</div>
 <div class="deck-downloads"><span>原版组牌文件</span><a href="/api/decks/base?download=1">基础版 · 212 张动物园牌 ↓</a><a href="/api/decks/marine?download=1">基础 + 海洋 · 266 张动物园牌 ↓</a><small>另附基础保护、终局及行动卡供给，替换牌已去重。</small></div>
 <div class="library-toolbar"><div class="library-tabs"><button class:chosen={kind==='all'} on:click={()=>kind='all'}>全部</button>{#each Object.entries(kindNames) as [k,n]}<button class:chosen={kind===k} on:click={()=>kind=k}>{n}</button>{/each}</div><input aria-label="搜索卡牌" placeholder="搜索牌号、名称、能力、条件或图标…" bind:value={query}/></div>
 <div class="library-caption"><span>{filtered.length} 条对应记录</span><span>悬停查看完整信息 · 点击查看规则 · 详细规则可展开</span></div>
 <div class="reference-grid" class:official-cards={$visualStyle==='reference'}>{#each filtered as c}{#if $visualStyle==='reference'}{#if c.kind==='action'}<button class="library-action-card" use:cardHover={c} on:click={()=>{current=c;showFacts=false}} aria-label={`查看原版 ${c.id} ${c.name}`}><ActionFace card={c} power={5}/><span class="library-action-meta"><b>{c.name}</b><small>{c.id}</small></span></button>{:else}<TableCard card={c} onselect={()=>{current=c;showFacts=false}}/>{/if}{:else}<button class="reference-card" use:cardHover={c} on:click={()=>{current=c;showFacts=false}}><div class="reference-card-top" class:animal={c.kind==='animal'} class:sponsor={c.kind==='sponsor'}><div class="reference-art">{#if c.kind==='action'}<ActionArt kind={actionKind(c)}/>{:else}<ReferenceArtwork card={c}><CardArt name={c.nameEn} tags={c.tags} kind={c.kind}/></ReferenceArtwork>{/if}</div><span class="ref-id">{c.id}</span></div><div class="reference-card-body"><p>{c.nameEn.replaceAll('_',' ')}</p><h2 title={c.name}>{c.name}</h2><div class="card-tags" title={c.tags.map(label).join('、')}>{#each c.tags as t}<span>{label(t)}</span>{/each}</div><div class="reference-numbers">{#each c.numbers.slice(0,3) as n}<span title={`${n.label} ${n.value}`}><small>{n.label}</small><b>{n.value}</b></span>{/each}</div><div class="reference-card-footer"><span>{c.id}</span><span>查看机制 ↗</span></div></div></button>{/if}{/each}</div>
 {#if deck&&filtered.length===0}<div class="empty-reference">没有匹配的卡牌。可以换一个牌号或清空筛选。</div>{/if}
 <section class="reference-sources panel"><h2>来源与规则核对</h2><p>公共查询数据只作为索引。发现差异时，以出版商规则、官方 FAQ、官方图录或原牌机制为准；逐卡记录尚未完成的核验点。</p><div>{#each deck?.sources||[] as s}<a href={s.url} target="_blank" rel="noreferrer">{s.label} ↗</a>{/each}</div></section>
 <footer>ARK NOVA · PRIVATE STRATEGY STUDY<span>独立实现 · 非官方产品 · 参考站素材按项目授权复用</span><button on:click={download}>下载完整卡组 JSON ↓</button></footer>
</main>
{#if current}{#key current.key}<CardRules card={current} onclose={()=>current=null}/>{/key}{/if}
<CardHover/>

