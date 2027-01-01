<script lang="ts">
 import {onDestroy} from 'svelte';
 import './open-card-palette.css';
 import './reference-fonts.css';
 import {visualStyle} from './visual-style';
 import ReferenceArtwork from './ReferenceArtwork.svelte';
 import ReferenceSponsorRewards from './ReferenceSponsorRewards.svelte';
 import ReferenceProjectBody from './ReferenceProjectBody.svelte';
 import ReferenceAnimalTop from './ReferenceAnimalTop.svelte';
 import {referenceArt,fullCardImageSrc} from './reference-art';
 import CardArt from './CardArt.svelte';import {cardFaceLines,faceRequirements,projectIconKind} from './card-face';import type {ReferenceCard} from './reference-types';
 import {label} from './types';import GameIcon from './GameIcon.svelte';import RewardBadge from './RewardBadge.svelte';
 import {cardHover} from './card-hover';
 import {locale,t,cardNameL,labelL,trServer} from './i18n';
 import ActionArt from './ActionArt.svelte';
 import CardHousing from './CardHousing.svelte';
 import CardLiveNumber from './CardLiveNumber.svelte';
 export let motionKey:string|undefined=undefined;export let motionOrigin='table:deck';export let motionReturn='table:discard';
 export let markOwner:string|null=null;export let markSeat=0;
 export let card:ReferenceCard;export let slot=0;export let selected=false;export let onselect:()=>void=()=>{};
 export let actionLabel='';export let actionable=false;export let disabled=false;export let disabledReason='';
 export let expanded=false;export let playableBadge=false;export let highlighted=false;export let discardBadge=false;export let onhover:(hovered:boolean)=>void=()=>{};
 let failed=false;let referenceFailedKey='';let fullImageFailedSrc='';let fullImgRetrySrc='';let fullImgRetry=0;let fullImgTimer:ReturnType<typeof setTimeout>|undefined;
 onDestroy(()=>{if(fullImgTimer)clearTimeout(fullImgTimer)});
 $: if($visualStyle||$locale){failed=false;referenceFailedKey='';fullImageFailedSrc='';fullImgRetrySrc='';fullImgRetry=0;if(fullImgTimer)clearTimeout(fullImgTimer);}
 function handleFullImageError(){
  const src=fullImageSrc||'';
  if(!src)return;
  if(fullImgRetrySrc!==src){
   fullImgRetrySrc=src;
   if(fullImgTimer)clearTimeout(fullImgTimer);
   fullImgTimer=setTimeout(()=>{if(fullImageSrc===src){fullImageFailedSrc='';fullImgRetry+=1;}},1200);
   return;
  }
  fullImageFailedSrc=src;
 }
 $: art=referenceArt(card);
 $: fullImageSrc=fullCardImageSrc(card,$locale);
 $: fullImageMode=$visualStyle==='image'&&!!fullImageSrc&&fullImageFailedSrc!==fullImageSrc;
 $: referenceMode=!fullImageMode&&($visualStyle==='reference'||$visualStyle==='image')&&!!art&&referenceFailedKey!==art.key;
 $: printedSponsor=referenceMode&&card.kind==='sponsor'&&art?.printedBadges;
 $: isProject=card.kind==='project'||card.kind==='baseProject';
 $: projectVisualBody=referenceMode&&isProject;
 $: projectCustomTopTab=referenceMode&&isProject&&!art?.printedBadges;
 $: projectPrimaryIcon=isProject?projectIconKind(facts):'conservation';
 $: projectSecondaryIcon=facts?.mechanism==='release'?'release_animal':facts?.mechanism==='breed'?'partner':'';
 $: officialAnimalUI=referenceMode&&animal;
 $: printedSponsorBottom=referenceMode&&card.kind==='sponsor'&&(art?.printedBadges||art?.printedBottom);
 $: marineCustomSponsor=referenceMode&&card.kind==='sponsor'&&!art?.printedBadges;
 $: pictureRatio=marineCustomSponsor?'745 / 566':art?`${art.width} / ${art.height}`:'160 / 110';
 $: imageKey=`${card.set}/${card.id}`;
 $: if(imageKey) failed=false;
 $: facts=card.facts as Record<string,any>;
 $: turtleWater=card.kind==='sponsor'&&card.set==='marine'&&card.id==='250'?facts.providedIcons?.water:undefined;
 $: marine=card.tags.includes('seaAnimal')||card.tags.includes('sea_animal')||card.tags.includes('sea');
 $: animal=card.kind==='animal';
 $: group=card.tags.find(t=>['bird','primate','herbivore','predator','bear','reptile'].includes(t))||'herbivore';
 $: face=cardFaceLines(card,$locale);$: prerequisites=faceRequirements(card,$locale);
 $: displayName=cardNameL(card,$locale);
 $: visibleFace=expanded?face:face.length>3?face.slice(0,2):face;
 $: showMoreEffects=!expanded&&face.length>3;
 $: showReefFooter=!expanded&&!showMoreEffects&&facts.isReefDweller&&visibleFace.length<=2;
 $: liveCost=card.liveValues?.cost;$: liveLevel=card.liveValues?.level;
 $: bg=marine?'#82c5d3':group==='reptile'?'#a1b68d':group==='predator'?'#c7b586':'#a8bb97';
</script>
<button {disabled} title={disabled?trServer(disabledReason,$locale):undefined} class:unavailable={disabled} data-motion-key={motionKey} data-motion-value={motionKey?card.id+JSON.stringify([card.liveValues?.cost,card.liveValues?.level]):undefined} data-motion-origin={motionKey?motionOrigin:undefined} data-motion-return={motionKey?motionReturn:undefined} class="table-card" class:full-image-style={fullImageMode} class:reference-style={referenceMode} class:project-visual-card={projectVisualBody} class:expanded class:selected class:highlighted class:actionable class:project={isProject} class:sponsor={card.kind==='sponsor'} class:endgame={card.kind==='endgame'} use:cardHover={expanded?null:card} on:pointerenter={()=>onhover(true)} on:pointerleave={()=>onhover(false)} on:click={onselect} aria-pressed={actionable?selected:undefined} aria-label={actionLabel||t($locale,`查看原版 ${card.id} ${card.name}`,`Inspect #${card.id} ${displayName}`)}>
 {#if selected}<span class="selection-mark" aria-hidden="true"><svg viewBox="0 0 16 16"><path d="m4 8 2.5 2.5L12 5"/></svg></span>{/if}
 {#if !expanded&&playableBadge}<span class="playable-pill" title={t($locale,'当前回合满足条件可直接打出','Playable this turn')}>{t($locale,'可打','Play')}</span>{/if}
 {#if !expanded&&discardBadge}<span class="discard-pill" title={t($locale,'未入选，本次将被弃置','Not kept; will be discarded')}>{t($locale,'将弃置','Discard')}</span>{/if}
 {#if slot}<b class="table-slot" aria-label={t($locale,`展示区位置 ${slot}`,`Display slot ${slot}`)}>{slot}</b>{/if}
 {#if markOwner!==null}<span class="owner-mark" class:opponent={markSeat===1} class:green={markSeat===2} class:gold={markSeat===3} title={t($locale,`${markOwner}的标记：弃牌时改进标记者手牌；被取走或打出时标记者得2钱币。`,`${markOwner}'s marker: goes to marker owner's hand if discarded; grants 2 money if taken or played.`)} aria-label={t($locale,`${markOwner}的展示区卡牌标记`,`${markOwner}'s display marker`)}><GameIcon kind="flag" size={23} framed={false}/></span>{/if}
 {#if fullImageMode&&fullImageSrc}
  <div class="full-image-frame">
   {#key `${fullImageSrc}:${fullImgRetry}`}<img class="full-card-art" src={fullImageSrc} alt={displayName} loading="lazy" on:error={handleFullImageError}/>{/key}
   {#if liveCost&&liveCost.current!==liveCost.printed}
    <span class="full-live-pill cost" class:animal-cost={animal} class:sponsor-cost={card.kind==='sponsor'} class:increased={liveCost.current>liveCost.printed} title={t($locale,'实时费用（含折扣/展示区加价）','Live cost (with modifiers)')}><CardLiveNumber value={liveCost} badge compact={!expanded}/></span>
   {/if}
   {#if liveLevel&&liveLevel.current!==liveLevel.printed}
    <span class="full-live-pill level" class:increased={liveLevel.current>liveLevel.printed} title={t($locale,'实时赞助商等级','Live sponsor level')}><CardLiveNumber value={liveLevel} badge compact={!expanded}/></span>
   {/if}
  </div>
 {:else}
 <div class="paper-picture" class:sponsor-custom-top={marineCustomSponsor} style={`--picture-color:${bg};--reference-art-ratio:${pictureRatio}`}>
  {#if marineCustomSponsor}
   <div class="sponsor-top-bar">
    <div class="sponsor-top-left">
     <span class="hex-badge" class:live-adjusted={liveLevel&&liveLevel.current!==liveLevel.printed}>{#if liveLevel}<CardLiveNumber value={liveLevel} badge compact={!expanded}/>{:else}{facts.level??'—'}{/if}</span>
     {#if liveCost&&liveCost.current>0}<span class="coin-badge"><CardLiveNumber value={liveCost} badge compact={!expanded}/></span>{/if}
     {#each prerequisites as req}<span class="sponsor-req-chip" title={req.hint}><GameIcon kind={req.icon} size={expanded?19:14}/>{#if req.value}<b>{req.value}</b>{/if}</span>{/each}
    </div>
    <div class="sponsor-top-tags">{#each card.tags as tag}<span title={labelL(tag,$locale)}><GameIcon kind={tag} size={expanded?20:15}/></span>{/each}{#if turtleWater}<span class="provided-water" title={t($locale,`提供 ${turtleWater} 个水图标`,`Provides ${turtleWater} water icon(s)`)} aria-label={t($locale,`提供 ${turtleWater} 个水图标`,`Provides ${turtleWater} water icon(s)`)}><GameIcon kind="water" size={expanded?20:15}/><b>{turtleWater}</b></span>{/if}</div>
   </div>
   <div class="sponsor-custom-art">
    <ReferenceArtwork {card} onerror={()=>referenceFailedKey=art?.key??''}><CardArt name={card.nameEn} tags={card.tags} kind={card.kind}/></ReferenceArtwork>
   </div>
  {:else}
   {#if card.kind==='action'}<ActionArt kind={facts.action||facts.category}/>{:else}<ReferenceArtwork {card} onerror={()=>referenceFailedKey=art?.key??''}><CardArt name={card.nameEn} tags={card.tags} kind={card.kind}/></ReferenceArtwork>{/if}

   {#if !failed&&!referenceMode}<img src={`/assets-local/${imageKey}.webp`} alt="" on:error={()=>failed=true}/>{/if}
   {#if officialAnimalUI}
    <ReferenceAnimalTop {card} {liveCost}/>
   {:else if projectCustomTopTab}
    <div class="project-top-tab" class:wide={!!projectSecondaryIcon} aria-hidden="true">
     <GameIcon kind={projectPrimaryIcon} size={expanded?34:23}/>
     {#if projectSecondaryIcon}<GameIcon kind={projectSecondaryIcon} size={expanded?30:20}/>{/if}
    </div>
   {:else}
    <div class="paper-costs">{#if !printedSponsor}{#if animal}<span class="hex-badge" class:size-only={facts.canBeInStandardEnclosure===false} title={facts.canBeInStandardEnclosure===false?'分类尺寸，不能据此进入标准饲养区':'标准饲养区需求'}>{facts.size??'—'}</span><span class="coin-badge">{#if liveCost}<CardLiveNumber value={liveCost} badge compact={!expanded}/>{:else}{facts.cost??'—'}{/if}</span>{:else if card.kind==='sponsor'}<span class="hex-badge" class:live-adjusted={liveLevel&&liveLevel.current!==liveLevel.printed}>{#if liveLevel}<CardLiveNumber value={liveLevel} badge compact={!expanded}/>{:else}{facts.level??'—'}{/if}</span>{#if liveCost&&liveCost.current>0}<span class="coin-badge"><CardLiveNumber value={liveCost} badge compact={!expanded}/></span>{/if}{:else if !referenceMode||!art?.printedBadges}<span class="project-badge"><GameIcon kind="conservation" size={25}/></span>{/if}{:else}{#if liveLevel&&liveLevel.current!==liveLevel.printed}<span class="hex-badge live-adjusted"><CardLiveNumber value={liveLevel} badge compact={!expanded}/></span>{/if}{#if liveCost&&liveCost.current>0}<span class="coin-badge"><CardLiveNumber value={liveCost} badge compact={!expanded}/></span>{/if}{/if}</div>
    {#if animal}<div class="paper-housing"><CardHousing {card} {expanded}/></div>{/if}
    {#if !printedSponsor}<div class="paper-prerequisites">{#each prerequisites as req}<span title={req.hint}><GameIcon kind={req.icon} size={16}/>{#if req.value}<b>{req.value}</b>{/if}</span>{/each}</div>
    <div class="paper-tags">{#each card.tags as tag}<span title={labelL(tag,$locale)}><GameIcon kind={tag} size={17}/></span>{/each}{#if turtleWater}<span class="provided-water" title={t($locale,`提供 ${turtleWater} 个水图标`,`Provides ${turtleWater} water icon(s)`)} aria-label={t($locale,`提供 ${turtleWater} 个水图标`,`Provides ${turtleWater} water icon(s)`)}><GameIcon kind="water" size={17}/><b>{turtleWater}</b></span>{/if}</div>{/if}
   {/if}
  {/if}
 </div>
 <div class="paper-name" title={displayName}>{#if officialAnimalUI&&card.set==='marine'}<span class="name-marine-badge" aria-hidden="true"><GameIcon kind="seahorse" size={expanded?16:12} framed={false}/></span>{/if}<span class="name-label" class:with-marine={officialAnimalUI&&card.set==='marine'}>{displayName}</span></div>
 <div class="paper-text" class:project-visual={projectVisualBody} class:peaceful={card.displayMode==='peaceful'}>{#if projectVisualBody}<ReferenceProjectBody {card}/>{:else}{#each visibleFace as line}<span class="face-line" class:reef={line.icon==='coral'}><GameIcon kind={line.icon} size={expanded?22:13} framed={false}/><span>{line.text}</span></span>{/each}{#if showMoreEffects}<span class="more-effects">{t($locale,`另有 ${face.length-2} 项 · 悬停查看`,`+${face.length-2} more · hover`)}</span>{:else if showReefFooter}<span class="reef-label"><GameIcon kind="coral" size={11} framed={false}/>{t($locale,'珊瑚礁住客','Reef Dweller')}</span>{/if}{/if}</div>
 <div class="paper-bottom"><small>{card.id}{card.set==='marine'?' · M':''}{#if facts.wave}<span class="official-wave" title={t($locale,'浪花效果','Wave')}><GameIcon kind="wave" size={expanded?36:26} framed={false}/></span>{/if}</small>{#if printedSponsorBottom}<ReferenceSponsorRewards {card}/>{:else}<div>{#each card.numbers.filter(n=>['吸引','保护点数','声望','魅力','印刷魅力','印刷保护点数','印刷声望'].includes(n.label)&&Number(n.value)>0) as n}<RewardBadge kind={n.label.includes('保护点数')?'conservation':n.label.includes('声望')?'reputation':'appeal'} value={n.value} title={trServer(n.label,$locale)}/>{/each}</div>{/if}</div>
 {/if}
</button>

<style>
 .table-card.full-image-style{display:block;padding:0;background:#1e261f;border-radius:7px;overflow:visible;flex:0 0 auto;height:auto;min-height:0;max-height:none;aspect-ratio:532 / 740}
 .table-card.full-image-style.expanded{min-height:0;height:auto;aspect-ratio:532 / 740}
 .full-image-frame{position:relative;width:100%;height:100%;border-radius:6px;overflow:hidden;background:#202921}
 .full-card-art{display:block;width:100%;height:100%;object-fit:cover;image-rendering:-webkit-optimize-contrast}
 .full-live-pill{position:absolute;left:2%;top:14.2%;z-index:3;display:inline-flex;align-items:center;padding:2px 5px;border-radius:5px;background:#1b553ff2;border:1.5px solid #a8ffcf;color:#fff;font-size:11px;font-weight:800;line-height:1;box-shadow:0 2px 5px #00000099}
 .full-live-pill.increased{background:#6e261ef2;border-color:#ffd2c7}
 .full-live-pill.level{top:2.2%;left:2%}
 .full-live-pill.sponsor-cost{top:43.5%;left:2%}
 .expanded .full-live-pill{padding:4px 8px;border-radius:7px;font-size:15px}
 .expanded .full-live-pill :global(.live-number.badge){gap:3px;font-size:15px}
 .expanded .full-live-pill :global(.live-number.badge del){font-size:12px}
 .expanded .full-live-pill :global(.live-number.badge strong){font-size:16px}
 .full-live-pill :global(.live-number.badge){width:auto;height:auto;gap:2px;font-size:11px;line-height:1}
 .full-live-pill :global(.live-number.badge del){position:static;font-size:9px;color:#cdebd9;opacity:.92}
 .full-live-pill :global(.live-number.badge strong){position:static;font-size:12px;color:#a8ffcf;font-weight:800}
 .full-live-pill :global(.live-number.badge.increased strong){color:#ffd2c7}
 .table-card.full-image-style .playable-pill,.table-card.full-image-style .discard-pill{bottom:6px;right:6px}
 .paper-tags .provided-water{display:flex;justify-content:center;gap:1px;width:auto;min-width:24px;padding-right:2px;border-radius:4px;font-size:10px}
 .table-card.reference-style{font-family:'Ark Reference Text','Microsoft YaHei',sans-serif;padding:0;border-radius:3px;grid-template-rows:auto 24px minmax(0,1fr) 25px;background-image:url('/reference-cards/card-backgrounds.jpg');background-size:700% 100%;background-position:33.3333% 0}
 .reference-style.sponsor{background-position:16.6667% 0}.reference-style.project{background-position:83.3333% 0}.reference-style.endgame{background-position:66.6667% 0}
 .reference-style .paper-picture{height:auto;aspect-ratio:var(--reference-art-ratio);border:0;border-radius:3px 3px 0 0}
 .reference-style .paper-name{position:relative;display:flex;align-items:center;justify-content:center;background:var(--open-card-animals);color:#221f17;border:0}.reference-style .name-label{overflow:hidden;text-overflow:ellipsis;padding:0 6px}.reference-style .name-label.with-marine{padding:0 14px}.reference-style .name-marine-badge{position:absolute;left:3px;display:flex;align-items:center;opacity:.92}.reference-style.sponsor .paper-name{background:var(--open-card-sponsors);color:#fff}.reference-style.project .paper-name{background:var(--open-card-projects);color:#fff}.reference-style.endgame .paper-name{background:var(--open-card-endgame);color:#fff}.official-wave{display:inline-flex;align-items:center;margin-left:3px}.official-wave :global(svg){width:26px;height:13px}.expanded .official-wave :global(svg){width:36px;height:17px}
 .reference-style .paper-text{padding:2px 4px 1px;gap:0}.reference-style .paper-text.project-visual{padding:2px 2px 0;align-items:center;justify-content:center}.reference-style.project-visual-card{grid-template-rows:auto 24px minmax(0,1fr) 15px}.reference-style.project-visual-card .paper-bottom{height:15px;padding:0 5px 1px}.reference-style.project-visual-card.expanded{grid-template-rows:auto 36px minmax(132px,auto) 24px}.reference-style.project-visual-card.expanded .paper-text.project-visual{padding:4px 4px 0}.reference-style.project-visual-card.expanded .paper-bottom{height:24px;padding:0 6px 2px}.reference-style .paper-bottom{height:22px;padding:0 5px 1px;border:0;align-items:center}
 .reference-style:not(.expanded) .face-line{height:17px;min-height:17px;font-size:12.5px;line-height:17px;gap:3px;font-weight:400}.reference-style:not(.expanded) .face-line :global(svg){width:14px;height:14px;flex-shrink:0}.reference-style:not(.expanded) .more-effects,.reference-style:not(.expanded) .reef-label{height:14px;line-height:14px;font-size:10.5px}
 .project-top-tab{position:absolute;left:0;top:0;z-index:2;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;width:31px;height:31px;padding:2px;box-sizing:border-box;background:#528b43;border-bottom-right-radius:9px;box-shadow:0 1px 6px #18231580}.project-top-tab.wide{height:54px;gap:3px}.expanded .project-top-tab{width:46px;height:46px;border-bottom-right-radius:13px}.expanded .project-top-tab.wide{height:82px;gap:5px}
 .reference-style.expanded{grid-template-rows:auto 36px minmax(144px,auto) 34px}.reference-style.expanded .paper-picture{height:auto}.reference-style.expanded .paper-bottom{height:34px;padding:0 6px 3px}

.table-card.unavailable{filter:grayscale(.9);opacity:.48;cursor:not-allowed;transform:none!important;box-shadow:none!important}.table-card.unavailable:hover{transform:none!important}

 .paper-housing{position:absolute;left:31px;right:26px;top:4px}.expanded .paper-housing{left:43px;right:64px;top:6px}
 .table-card.expanded{--card-width:100%;--card-height:auto;min-height:464px;max-height:none;grid-template-rows:182px 36px minmax(144px,auto) 32px;padding:8px;cursor:default;transform:none;transition:none}.expanded:hover{transform:none;box-shadow:0 2px 3px #3c321b3d}.expanded .paper-picture{height:182px}.expanded .paper-name{height:36px;line-height:18px;font-size:17px;padding:0 5px;display:flex;align-items:center;justify-content:center;white-space:normal;overflow:visible}.expanded .paper-text{padding:12px 6px;gap:7px;overflow:visible}.expanded .face-line{height:auto;min-height:23px;font-size:15px;line-height:23px;white-space:normal;align-items:flex-start}.expanded .face-line>span{overflow:visible;text-overflow:clip;overflow-wrap:anywhere}.expanded .face-line :global(svg){flex-shrink:0}.expanded .paper-bottom{height:32px}.expanded .paper-bottom small{font-size:11px}.expanded .paper-tags{display:grid;grid-template-columns:repeat(2,25px);gap:4px}.expanded .paper-tags span{width:25px;height:25px}.expanded .paper-tags :global(svg){width:25px;height:25px}.expanded .paper-costs{gap:5px;left:6px;top:6px}.expanded .hex-badge,.expanded .coin-badge{width:32px;height:32px;font-size:17px}.expanded .paper-prerequisites{flex-wrap:wrap;gap:4px;bottom:5px;left:5px}.expanded .paper-prerequisites>span{height:24px}.expanded .paper-prerequisites :global(svg){width:22px;height:22px}.expanded .paper-prerequisites b{font-size:13px}.expanded .reef-label{font-size:12px;height:18px}.expanded .paper-picture :global(.card-art){height:100%}
 .face-line{height:18px;min-height:18px;display:flex;align-items:center;gap:3px;font-size:12px;line-height:18px;white-space:nowrap;font-weight:400}.face-line>span{overflow:hidden;text-overflow:ellipsis}.face-line.reef{color:#246877}.paper-text.peaceful{box-shadow:inset 3px 0 #4593b0}.more-effects,.reef-label{font-size:9px;color:#67766b;display:flex;align-items:center;gap:3px;height:14px;line-height:14px}.paper-prerequisites{position:absolute;bottom:3px;left:3px;right:3px;display:flex;gap:3px}.paper-prerequisites>span{display:flex;align-items:center;gap:1px;height:18px;padding:1px 2px;background:#f5eedbdb;border:1px solid #746647;border-radius:3px}.paper-prerequisites b{font-size:10px;line-height:12px}.paper-bottom small{display:flex;align-items:center;gap:2px}

 .table-card{--card-width:140px;--card-height:222px;box-sizing:border-box;font-family:Arial,'Microsoft YaHei',sans-serif;position:relative;display:grid;grid-template-rows:87px 24px minmax(0,1fr) 24px;padding:5px 4px 4px;width:var(--card-width);min-width:var(--card-width);max-width:var(--card-width);height:var(--card-height);min-height:var(--card-height);max-height:var(--card-height);flex:0 0 auto;background:linear-gradient(110deg,#f8f0d7,#eae0bf);border:1px solid #bdb399;border-radius:7px;box-shadow:0 2px 5px #352e231f,inset 0 1px #fff9;cursor:pointer;color:#302d22;text-align:left;transition:transform .12s,box-shadow .12s}
 .table-card:hover{transform:translateY(-3px);box-shadow:0 6px 12px #3c321b45}.table-card.selected,.table-card.actionable.selected{outline:none;border-color:#387a71;box-shadow:0 0 0 2px #4d968554,0 5px 12px #254d4433}.selection-mark{position:absolute;right:5px;top:-8px;z-index:4;display:grid;place-items:center;width:19px;height:19px;border-radius:50%;background:#34766b;color:white;box-shadow:0 1px 4px #213d3833;pointer-events:none}.selection-mark svg{width:15px;height:15px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}.table-card:focus-visible{outline:2px solid #477e9b;outline-offset:3px}
 
 .table-slot{box-sizing:border-box;position:absolute;right:3px;top:-23px;display:grid;place-items:center;width:22px;height:19px;border:0;border-radius:3px;background:#644b31e8;color:#fff5d5;font-size:12px;line-height:1;z-index:2;font-variant-numeric:tabular-nums;pointer-events:none}
 .paper-picture{height:87px;background:radial-gradient(ellipse at 28% 20%,#fff4,transparent 80%),var(--picture-color);position:relative;overflow:hidden;border:1px solid #ada078;border-radius:3px 3px 0 0}.paper-picture img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}.paper-picture.sponsor-custom-top{display:flex;flex-direction:column;background:none}.sponsor-top-bar{flex:0 0 29.3%;display:flex;align-items:center;justify-content:space-between;gap:4px;padding:2px 4px;box-sizing:border-box;background:linear-gradient(90deg,#84aad1,#5084ab 68%,#6c9cc4);border-bottom:1px solid #2b5575}.sponsor-top-left,.sponsor-top-tags{display:flex;align-items:center;gap:3px}.sponsor-req-chip{display:inline-flex;align-items:center;gap:1px;padding:1px 3px;background:#eef5fbeb;border:1px solid #4c6c84;border-radius:3px;font-size:10px;line-height:12px;color:#1b3b4e}.sponsor-req-chip b{font-size:10px;font-weight:700}.sponsor-top-tags>span{box-sizing:border-box;display:inline-flex;align-items:center;justify-content:center;gap:1px;border:1px solid #fffb;background:#f6df95;border-radius:50%;min-width:17px;height:17px;color:#3e4932;box-shadow:0 1px 2px #24321d22}.sponsor-top-tags>.provided-water{border-radius:4px;width:auto;padding:0 2px;font-size:10px;font-weight:700}.sponsor-custom-art{flex:1 1 auto;min-height:0;width:100%;overflow:hidden}.sponsor .hex-badge{background:#2d6d8e}.expanded .sponsor-top-tags>span{width:25px;height:25px}.expanded .sponsor-top-tags>.provided-water{width:auto;padding:0 4px;font-size:12px}
 .paper-costs{position:absolute;left:4px;top:4px;display:flex;flex-direction:column;gap:4px}.hex-badge,.coin-badge{box-sizing:border-box;display:grid;place-items:center;width:23px;height:23px;font-size:12px;line-height:1;font-weight:bold;color:#fffaf0;background:#626353;box-shadow:0 1px 2px #22332266;font-variant-numeric:tabular-nums}.hex-badge{clip-path:polygon(25% 0,75% 0,100% 50%,75% 100%,25% 100%,0 50%);background:#8a7760}.hex-badge.size-only{background:#ad5749}.coin-badge{border-radius:50%;background:#f4d37e;color:#5d4827;border:1px solid #ffedb5}
 .hex-badge.live-adjusted,.sponsor .hex-badge.live-adjusted{clip-path:none;border-radius:4px;width:auto;min-width:23px;height:20px;padding:0 3px;background:#1b553f;border:1.5px solid #a8ffcf;color:#ffffff;box-shadow:0 1px 4px #0000008c}
 .expanded .hex-badge.live-adjusted,.expanded.sponsor .hex-badge.live-adjusted{width:auto;min-width:34px;height:28px;padding:0 5px;border-radius:5px}
 .hex-badge.live-adjusted :global(.live-number.badge){width:auto;height:auto;gap:1.5px;align-items:baseline;font-size:12px;line-height:1}
 .hex-badge.live-adjusted :global(.live-number.badge del){position:static;font-size:8.5px;line-height:1;color:#cdebd9;opacity:.92}
 .hex-badge.live-adjusted :global(.live-number.badge strong){position:static;font-size:12.5px;line-height:1;font-weight:800;color:#ffffff}
 .hex-badge.live-adjusted :global(.live-number.badge.reduced strong){color:#a8ffcf}
 .hex-badge.live-adjusted :global(.live-number.badge.increased strong){color:#ffd2c7}
 .expanded .hex-badge.live-adjusted :global(.live-number.badge){gap:3px;font-size:17px}
 .expanded .hex-badge.live-adjusted :global(.live-number.badge del){font-size:12px}
 .expanded .hex-badge.live-adjusted :global(.live-number.badge strong){font-size:17px}
 .paper-tags{position:absolute;right:4px;top:4px;display:flex;gap:3px;flex-direction:column}.paper-tags span{box-sizing:border-box;display:grid;place-items:center;border:1px solid #fff9;background:#f6df95;border-radius:50%;height:17px;width:17px;color:#3e4932;box-shadow:0 1px 2px #24321d22}
 .paper-name{box-sizing:border-box;height:24px;font-size:12px;font-weight:bold;background:#e9bb43;padding:0 4px;line-height:24px;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;border-bottom:1px solid #a07d3a44}.sponsor .paper-name{background:#83becb;color:#1b4654}.project .paper-name{background:#759360;color:#fff}
 .paper-text{box-sizing:border-box;min-height:0;overflow:hidden;display:flex;flex-direction:column;justify-content:flex-start;gap:1px;padding:5px 3px 2px}
 .paper-bottom{height:24px;display:flex;justify-content:space-between;align-items:center;border-top:1px solid #bda97766;padding-top:3px}.paper-bottom small{font-size:8px;color:#786d57;white-space:nowrap}.paper-bottom>div{display:flex;gap:3px}.project-badge{font-size:23px;color:#fff}
 @media(prefers-reduced-motion:reduce){.table-card{transition:none}.table-card:hover{transform:none}}
.table-card.highlighted{outline:2px solid #1f7a8c;outline-offset:2px;box-shadow:0 0 0 4px #1f7a8c45,0 6px 14px #144a5544}
.playable-pill{position:absolute;right:4px;bottom:28px;z-index:3;padding:1px 5px;border-radius:999px;background:#276b57eb;color:#f6fae9;font-size:10px;font-weight:700;line-height:14px;box-shadow:0 1px 3px #0004;pointer-events:none}
.discard-pill{position:absolute;right:4px;bottom:28px;z-index:3;padding:1px 5px;border-radius:999px;background:#a83f32ec;color:#fff5f2;font-size:10px;font-weight:700;line-height:14px;box-shadow:0 1px 3px #0004;pointer-events:none}
.owner-mark{position:absolute;left:50%;top:55px;transform:translateX(-50%);display:grid;place-items:center;width:30px;height:30px;border-radius:50%;background:#a34836;border:2px solid #ffedc3;box-shadow:0 2px 5px #0004;color:#fff8df;font-size:24px;line-height:26px;z-index:3;pointer-events:auto}.owner-mark.opponent{background:#337992}.owner-mark.green{color:#527b3b;background:#d3e2b5;border-color:#537b3c}.owner-mark.gold{color:#916b13;background:#f0dda0;border-color:#a78229}.expanded .paper-bottom :global(.reward-badge){width:30px;height:25px;font-size:16px}
@media(max-width:640px){.playable-pill,.discard-pill{top:-7px;left:50%;right:auto;bottom:auto;transform:translateX(-50%);padding:1px 6px;font-size:9px;line-height:12px;white-space:nowrap}}</style>

