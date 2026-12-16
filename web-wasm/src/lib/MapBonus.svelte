<script lang="ts">
 import GameIcon from './GameIcon.svelte';export let id='';
 const kinds:Record<string,string>={take_card_1:'cards',clever_1:'clever',partner_zoo_1:'partner',university_1:'university',worker_1:'worker',marketing_1:'sponsors',paid_sponsor_by_level:'sponsors',free_kiosk_1:'kiosk',rescue_digging_1:'animals',store_1:'cards',storage_1:'cards',store_card_1:'cards',mark_1:'flag',adapt_1:'endgame',wave_1:'wave',extra_shift_1:'worker',shark_attack_1:'sea_animal',multiplier_1:'multiplier'};
 $: resource=id.match(/^(money|reputation|x)_(\d+)$/);
 $: kind=resource?resource[1]:kinds[id]||'condition';
</script>
<GameIcon {kind} size={27} framed={false}/>{#if resource}<rect x="16" y="16" width="16" height="14" rx="4" fill="#f6e6b3"/><text x="24" y="27" text-anchor="middle" fill="#334a37" style="font:bold 12px Arial">{resource[2]}</text>{/if}
