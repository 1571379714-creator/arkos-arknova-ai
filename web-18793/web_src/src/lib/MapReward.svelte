<script lang="ts">
 import {effectText,type MapEffect} from './map-types';import GameIcon from './GameIcon.svelte';
 export let effects:MapEffect[]=[];
 export let recurring=false;
 const symbol=(e:MapEffect)=>e.op==='gain'?({money:'$',appeal:'▱',conservation:'♧',reputation:'◆',x_tokens:'X'}[e.resource||'']||'+'):({hire_worker:'♟',upgrade_action_card:'II',snap:'▤',take_card:'▤',optional_build:'⬡',optional_choose_and_build:'⬡',optional_move_action_card:'↤',gain_partner_zoo:'⚑',gain_university:'U',optional_play_sponsor_for_money:'@',optional_extra_action:'↻',optional_pouch_hand_cards:'▱',place_multiplier_token:'×2',remove_continent_area_marker:'⚑',return_association_worker:'♟',store_hand_card:'▣',take_display_cards:'▤',mask_next_action_strength:'↑',optional_play_sponsor:'@',optional_remove_empty_standard_enclosure:'⚒',adaptation:'↔',unlock_map_ability:'↑'}[e.op]||'★');
 const short=(e:MapEffect)=>e.op==='gain'?`${effectText(e)}`:({hire_worker:'协会事务员',upgrade_action_card:'升级',snap:'精选',take_card:'拿牌',optional_build:'免费建造',optional_choose_and_build:'特殊建筑',optional_move_action_card:`机灵 ${e.repeat||1}`,gain_partner_zoo:'合作动物园',gain_university:'大学',optional_play_sponsor_for_money:'付钱赞助商',optional_extra_action:'额外行动',optional_pouch_hand_cards:`育儿袋 ${e.maximum}`,place_multiplier_token:'双重标记',remove_continent_area_marker:'洲区奖励',return_association_worker:'收回协会事务员',store_hand_card:'储藏',take_display_cards:'全部动物',mask_next_action_strength:'提升强度',optional_play_sponsor:e.moneyCost===0?'免费人物':'付钱赞助商',optional_remove_empty_standard_enclosure:'拆迁',adaptation:`调整 ${e.count||1}`,unlock_map_ability:'弃牌增强'}[e.op]||'特殊奖励');
 $: description=effects.length?effects.map(effectText).join('，')+(recurring?'；立即获得，并在每次收入时再次获得':''):'无额外奖励';
</script>
<span class="map-reward" class:recurring class:empty={!effects.length} title={description} aria-label={description}>
 <b aria-hidden="true">{#if effects.length}<GameIcon kind={effects[0].op==='gain'?(effects[0].resource==='x_tokens'?'x':effects[0].resource||'condition'):({hire_worker:'worker',upgrade_action_card:'upgrade',snap:'cards',take_card:'cards',optional_build:'build',optional_choose_and_build:'build',optional_move_action_card:'clever',gain_partner_zoo:'partner',gain_university:'university',return_association_worker:'worker',place_multiplier_token:'ongoing',store_hand_card:'cards',optional_play_sponsor_for_money:'sponsors',adaptation:'endgame'} as Record<string,string>)[effects[0].op]||'condition'} size={23} framed={false}/>{:else}—{/if}</b>
 <small>{effects.length?effects.map(short).join(' / '):'无奖励'}</small>
 {#if recurring}<i aria-hidden="true"><GameIcon kind="income" size={11} framed={false}/></i>{/if}
</span>
<style>
 .map-reward{box-sizing:border-box;position:relative;width:100%;height:43px;display:grid;grid-template-rows:22px 13px;gap:1px;align-content:center;justify-items:center;background:#eddfa7;border:1px solid #a89762;border-radius:5px;color:#4a452d;overflow:hidden;box-shadow:inset 0 1px #fff9}
 .map-reward.recurring{background:#ddd0e4;border-color:#a28fa9;color:#58445f}.map-reward.empty{background:#eee9db;border-color:#c1b99f;color:#8d8979}
 b{font:700 19px/22px Georgia,'Microsoft YaHei',serif;font-variant-numeric:tabular-nums;white-space:nowrap}
 small{font:9px/13px 'Microsoft YaHei',sans-serif;max-width:100%;padding:0 2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 i{position:absolute;top:2px;right:3px;font:10px/1 sans-serif}
</style>
