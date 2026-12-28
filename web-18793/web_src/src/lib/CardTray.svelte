<script lang="ts">
 import {closeCardHover} from './card-hover';
 import {locale,t} from './i18n';
 export let active:'hand'|'objectives'='hand';export let open=true;
 export let handCount=0;export let objectiveCount=0;
 let tabs:HTMLElement;
 function select(value:'hand'|'objectives'){closeCardHover();active=value;open=true}
 function keydown(e:KeyboardEvent){if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();select(e.key==='Home'?'hand':e.key==='End'?'objectives':active==='hand'?'objectives':'hand');(tabs.querySelectorAll('button')[active==='hand'?0:1] as HTMLButtonElement)?.focus()}
</script>
<section class="hand card-tray" class:collapsed={!open} aria-label={t($locale,'你的私密卡牌','Your Private Cards')}>
 <div class="tray-handle">
  <div class="tray-tabs" role="tablist" aria-label={t($locale,'私密卡牌类别','Private Card Tabs')} tabindex="-1" bind:this={tabs} on:keydown={keydown}>
   <button id="hand-tab" role="tab" aria-selected={active==='hand'} aria-controls="private-card-panel" tabindex={active==='hand'?0:-1} class:active={active==='hand'} on:click={()=>select('hand')}>{t($locale,'手牌','Hand')} <b>{handCount}</b></button>
   <button id="objectives-tab" role="tab" aria-selected={active==='objectives'} aria-controls="private-card-panel" tabindex={active==='objectives'?0:-1} class:active={active==='objectives'} on:click={()=>select('objectives')}>{t($locale,'终局计分','Scoring')} <b>{objectiveCount}</b></button>
  </div>
  <button class="tray-toggle" aria-expanded={open} aria-controls="private-card-panel" aria-label={t($locale,`${open?'收起':'展开'}${active==='hand'?'手牌':'终局计分卡牌'}`,`${open?'Collapse':'Expand'} ${active==='hand'?'Hand':'Final Scoring'}`)} title={open?t($locale,'收起卡牌托盘','Collapse tray'):t($locale,'展开卡牌托盘','Expand tray')} on:click={()=>{closeCardHover();open=!open}}>{open?'▾':'▴'}</button>
 </div>
 <div id="private-card-panel" class="tray-panel" role="tabpanel" aria-labelledby={active==='hand'?'hand-tab':'objectives-tab'} hidden={!open}>
  <div class="tray-heading"><b>{active==='hand'?t($locale,'你的手牌','Your Hand'):t($locale,'你的终局计分卡牌','Your Final Scoring Cards')}</b><small>{t($locale,'仅自己可见 · 悬停查看完整信息','Private · Hover for full details')}</small></div>
  <div class="card-row"><slot/></div>
 </div>
</section>
<style>
 section.hand.card-tray{position:fixed;bottom:0;left:7px;z-index:30;box-sizing:border-box;width:calc(100vw - 14px);max-width:none;min-width:0;height:272px;padding:8px 9px 5px;border:2px solid #747c48;border-radius:0 7px 0 0;background:#d0d0a4f5;box-shadow:0 -2px 12px #33352b44;font:12px/18px Arial,'Microsoft YaHei',sans-serif;color:#3b553c}
 section.hand.card-tray.collapsed{height:0!important;padding:0!important;border:0!important;box-shadow:none}.card-tray .tray-handle{position:absolute;top:-34px;left:-2px;height:34px;display:flex!important;gap:0}.card-tray .tray-tabs{display:flex}.card-tray .tray-handle button{box-sizing:border-box;height:34px;min-width:0;padding:0 9px;background:#e5e4cc;border:1px solid #858d5e;border-bottom:0;color:#526347;font:12px/32px Arial,'Microsoft YaHei',sans-serif;cursor:pointer;white-space:nowrap}.card-tray .tray-tabs button{width:126px;border-radius:6px 6px 0 0;display:flex;align-items:center;justify-content:center;gap:7px}.card-tray .tray-tabs button.active{background:#d0d0a4;color:#284e3d;border-top:3px solid #497b65;font-weight:bold}.card-tray .tray-tabs b{font-size:11px;line-height:18px;min-width:18px;border-radius:10px;background:#f3f0da}.card-tray .tray-handle .tray-toggle{width:34px;border-radius:6px 6px 0 0;font-size:19px}.card-tray .tray-panel{height:100%;min-width:0}.card-tray .tray-heading{display:flex;align-items:center;justify-content:space-between;height:21px;gap:8px}.tray-heading b{font-size:12px;line-height:20px}.tray-heading small{font-size:10px;white-space:nowrap;color:#727a5d}.card-tray .card-row{display:flex;flex-wrap:nowrap;gap:8px;align-items:flex-start;height:237px;max-height:none;overflow-x:auto;overflow-y:hidden;padding:6px 3px 5px;scrollbar-width:thin}.card-tray .card-row :global(.table-card){flex:none}.card-tray .card-row :global(.tray-empty){font-size:12px;padding:15px}.card-tray button:focus-visible{outline:3px solid #448c99;outline-offset:-3px}
 @media(max-width:900px){section.hand.card-tray{width:calc(100% - 14px)}}
 @media(max-width:640px){
  section.hand.card-tray{left:4px;width:calc(100% - 8px);padding-bottom:env(safe-area-inset-bottom,0px)}
  .card-tray .tray-handle{top:-36px;height:36px;left:0;max-width:100%}
  .card-tray .tray-handle button{height:36px;line-height:34px;font-size:12px;touch-action:manipulation}
  .card-tray .tray-tabs button{width:auto;min-width:94px;padding:0 11px;gap:5px}
  .card-tray .tray-handle .tray-toggle{width:40px}
 }
 @media(max-width:480px){.tray-heading small{display:none}}
</style>
